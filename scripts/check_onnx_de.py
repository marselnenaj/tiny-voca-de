"""Compare an exact-noise ONNX export with the PyTorch model on German text.

    TINY_VOCA_FRONTEND=de python check_onnx_de.py --checkpoint inference.pt --onnx exact.onnx
        [--baseline other-exact.onnx] [--wavs DIR] [--threads 4]

``--onnx`` (and ``--baseline``) are exports made with ``--external-noise``.
Every sentence is synthesized for every voice with the same noise by
``TinyVoca.synthesize`` and by each graph. Reported per voice, worst sentence:
the largest sample difference relative to the reference peak, and the mean
absolute log-mel difference in dB (80 bands, 1024/256 STFT). With
``--baseline`` the same two numbers are also given between the two graphs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from tiny_voca.infer import load_model, match_frontend
from tiny_voca.text import phonemize

# (text, speed, pitch_shift, pitch_range)
CASES = (
    ("Ja.", 1.0, 0.0, 1.0),
    ("Guten Morgen! Wie geht es dir heute?", 1.0, 0.0, 1.0),
    ("Weißt du was? Ich finde, wir sind für heute richtig weit gekommen. Morgen machen wir mit dem Menü weiter.", 1.0, 0.0, 1.0),
    ("Der Zug nach München fährt um 17:45 Uhr von Gleis 12 ab und kostet 89,50 Euro.", 1.0, 0.0, 1.0),
    ("Fischers Fritz fischt frische Fische, frische Fische fischt Fischers Fritz.", 1.0, 0.0, 1.0),
    ("Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich.", 1.3, 0.12, 1.4),
    ("Nach einer langen und beschwerlichen Reise über die verschneiten Berge erreichten die Wanderer endlich das kleine Dorf am "
     "Ufer des Sees, wo man sie mit warmem Essen, einem Platz zum Schlafen und vielen neugierigen Fragen über den Weg empfing, "
     "den sie hinter sich gebracht hatten, und über die Städte, die sie unterwegs gesehen hatten.", 1.0, 0.0, 1.0),
)


def mel_filters(rate, fft, bands):
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = hz(np.linspace(mel(0), mel(rate / 2), bands + 2))
    bins = np.linspace(0, rate / 2, fft // 2 + 1)
    up = (bins[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins[None]) / (edges[2:] - edges[1:-1])[:, None]
    return torch.tensor(np.clip(np.minimum(up, down), 0, None), dtype=torch.float32)


def log_mel(audio, filters):
    spectrum = torch.stft(torch.as_tensor(audio), 1024, 256, window=torch.hann_window(1024), return_complex=True).abs()
    return 20 * torch.log10((filters @ spectrum).clamp_min(1e-5))


def compare(a, b, filters):
    """(max abs difference / peak of b, mean abs log-mel difference in dB)."""
    return float(np.abs(a - b).max() / np.abs(b).max()), float((log_mel(a, filters) - log_mel(b, filters)).abs().mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--wavs", type=Path, help="Write the reference and exported audio here")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, "cpu")
    c = model.config
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    graphs = {"onnx": ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])}
    if args.baseline:
        graphs["baseline"] = ort.InferenceSession(str(args.baseline), options, providers=["CPUExecutionProvider"])
    filters = mel_filters(c.sample_rate, 1024, 80)
    worst, failed = {}, False
    for number, (text, speed, shift, spread) in enumerate(CASES):
        phones = phonemize(text)
        tokens, stress = torch.tensor([phones.ids]), torch.tensor([phones.stress])
        for voice, name in enumerate(c.speakers):
            reference, lengths, details = model.synthesize(tokens, stress, torch.tensor([len(phones)]), torch.tensor([voice]),
                                                           speed=speed, pitch_shift=shift, pitch_range=spread)
            reference = reference[0, :int(lengths[0])].numpy()
            noise = np.zeros((1, c.hop * c.max_frames), dtype=np.float32)
            noise[0, :len(reference)] = torch.randn(len(reference), generator=torch.Generator().manual_seed(0)).numpy()
            one = lambda value: np.array([value], dtype=np.float32)
            feed = {"tokens": tokens.numpy(), "stress": stress.numpy(), "voice": np.array([voice]), "speed": one(speed),
                    "pitch_shift": one(shift), "pitch_range": one(spread), "noise": noise}
            row = {"sentence": number, "voice": name, "tokens": len(phones), "seconds": round(len(reference) / c.sample_rate, 2)}
            audio = {}
            for label, graph in graphs.items():
                gfeed = dict(feed)
                if any(i.name == "style" for i in graph.get_inputs()):
                    gfeed["style"] = np.array([0], dtype=np.int64)
                audio[label], durations = graph.run(None, gfeed)
                same = bool((durations == details["durations"].numpy()).all()) and audio[label].shape[1] == len(reference)
                row[f"{label}_same_durations"] = same
                if not same:
                    failed = True
                    continue
                row[f"{label}_vs_torch"] = compare(audio[label][0], reference, filters)
            if len(audio) == 2 and audio["onnx"].shape == audio["baseline"].shape:
                row["onnx_vs_baseline"] = compare(audio["onnx"][0], audio["baseline"][0], filters)
            for key, value in row.items():
                if isinstance(value, tuple):
                    best = worst.setdefault((name, key), [0.0, 0.0])
                    best[0], best[1] = max(best[0], value[0]), max(best[1], value[1])
                    row[key] = [float(f"{value[0]:.3g}"), float(f"{value[1]:.3g}")]
            print(json.dumps(row, ensure_ascii=False))
            if args.wavs:
                import soundfile as sf
                args.wavs.mkdir(parents=True, exist_ok=True)
                sf.write(args.wavs / f"s{number}-{name}-torch.wav", reference, c.sample_rate)
                for label, samples in audio.items():
                    sf.write(args.wavs / f"s{number}-{name}-{label}.wav", samples[0], c.sample_rate)
    print("worst per voice (max abs diff / peak, mean abs log-mel dB):")
    for (name, key), (sample, mel) in sorted(worst.items()):
        print(f"  {name} {key}: {sample:.3g}  {mel:.3g} dB")
    if failed:
        raise SystemExit("durations or length differ from the PyTorch model")


if __name__ == "__main__":
    main()
