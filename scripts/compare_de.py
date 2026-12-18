"""Compare German text-to-speech models on the 30 held-out test sentences: speed and Whisper word error rate.

Every model gets the same sentences (`voice-design/scripts.jsonl`, split "test"; numbers already spelled out),
runs on the CPU with the same number of ONNX Runtime threads and is timed from the text string to the audio,
phonemes included. Each model may live in its own Python environment; only `synth` runs there.

    # 1. speech, one call per model (writes <out>/<label>-<n>.wav and <out>/<label>.json)
    TINY_VOCA_FRONTEND=de python scripts/compare_de.py synth tiny --model tiny-voca-de.onnx --out cmp
    python scripts/compare_de.py synth piper --model de_DE-thorsten-medium.onnx --out cmp     # needs piper-tts
    python scripts/compare_de.py synth apptor --model <apptor-tiny-tts dir> --out cmp         # adds --no-vocos runs
    # 2. Whisper small (German) on every file, then a Markdown table
    python scripts/compare_de.py score --out cmp                                              # needs faster-whisper

Speed: audio seconds / compute seconds over all sentences, best of three rounds after a warm-up.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import time
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_sentences():
    rows = [json.loads(line) for line in (ROOT / "voice-design" / "scripts.jsonl").read_text(encoding="utf-8").splitlines()]
    return [row["text"] for row in rows if row["split"] == "test"]


def session(path, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def tiny_voices(model, threads):
    from tiny_voca.text import phonemize, frontend, frontend_fingerprint, DE_REVISIONS, set_de_revision
    from tiny_voca.infer import sentences, finished
    meta = json.loads(Path(model).with_suffix(".json").read_text(encoding="utf-8"))
    if frontend() == "de" and meta.get("frontend") and meta["frontend"] != frontend_fingerprint():
        for rev in DE_REVISIONS:
            set_de_revision(rev)
            if frontend_fingerprint() == meta["frontend"]:
                break
    run = session(model, threads)
    has_style = any(i.name == "style" for i in run.get_inputs())
    one = lambda value: np.array([value], np.float32)

    def voice(index):
        def model_call(phones):
            feed = {"tokens": np.array([phones.ids], np.int64), "stress": np.array([phones.stress], np.int64),
                    "voice": np.array([index], np.int64), "speed": one(1), "pitch_shift": one(0), "pitch_range": one(1)}
            if has_style:
                feed["style"] = np.array([0], np.int64)
            return run.run(["audio"], feed)[0][0]

        def speak(text):
            return np.concatenate([model_call(phonemize(part)) for part in sentences(finished(text))])
        return speak, model_call

    for index, name in enumerate(meta["voices"]):
        speak, model_call = voice(index)
        yield f"tiny-voca-de {name}", speak, meta["sample_rate"], (phonemize, model_call)


def piper_voices(model, threads):
    from piper import PiperVoice
    voice = PiperVoice.load(str(model))
    voice.session = session(model, threads)
    speak = lambda text: np.concatenate([chunk.audio_float_array for chunk in voice.synthesize(text)])

    def phonemize(text):
        return [voice.phonemes_to_ids(sentence) for sentence in voice.phonemize(text)]

    def model_call(ids):
        return [voice.phoneme_ids_to_audio(sentence) for sentence in ids]
    yield f"Piper {Path(model).stem}", speak, voice.config.sample_rate, (phonemize, model_call)


def apptor_voices(folder, threads):
    sys.path.insert(0, str(folder))
    from speak import Speaker
    for vocos in (True, False):
        speaker = Speaker(Path(folder) / "apptor-tiny-tts-de.onnx", vocos=vocos, threads=threads)
        for name in speaker.voices:
            label = f"apptor {name}" + ("" if vocos else " without Vocos")
            yield label, (lambda text, name=name, speaker=speaker: speaker.speak(text, voice=name)), speaker.meta["sample_rate"], \
                (lambda text, speaker=speaker: list(speaker._pieces(text, austrian=False)),
                 lambda pieces, name=name, speaker=speaker: _apptor_model(speaker, pieces, name))


def _apptor_model(speaker, pieces, name):
    """apptor's speak() without the letter-to-sound step: the speech model, and Vocos when it is on."""
    one = lambda value: np.array([value], np.float32)
    for p in pieces:
        feed = {"tokens": np.array([p.ids], np.int64), "stress": np.array([p.stress], np.int64),
                "voice": np.array([speaker.meta["voices"].index(name)], np.int64), "speed": one(1), "pitch_shift": one(0),
                "pitch_range": one(1)}
        audio = speaker.tts.run(["audio"], feed)[0]
        if speaker.vocos is not None:
            speaker.vocos.run(None, {"audio": audio, **speaker.kernels})


def best_time(work, rounds=3):
    work()
    times = []
    for _ in range(rounds):
        started = time.perf_counter()
        work()
        times.append(time.perf_counter() - started)
    return min(times)


def write_wav(path, audio, rate):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def synth(args):
    texts = test_sentences()
    voices = {"tiny": tiny_voices, "piper": piper_voices, "apptor": apptor_voices}[args.system](args.model, args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    for label, speak, rate, parts in voices:
        audio = [speak(text) for text in texts]
        seconds = sum(len(a) for a in audio) / rate
        result = {"label": label, "audio_seconds": round(seconds, 2), "threads": args.threads,
                  "text_to_audio": round(seconds / best_time(lambda fn=speak: [fn(text) for text in texts]), 1)}
        if parts:
            phonemize, model_call = parts
            phones = [phonemize(text) for text in texts]
            result["model_only"] = round(seconds / best_time(lambda fn=model_call, ps=phones: [fn(p) for p in ps]), 1)
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        for n, a in enumerate(audio, 1):
            peak = float(np.abs(a).max()) or 1.0
            write_wav(args.out / f"{slug}-{n:02d}.wav", a * min(1.0, 0.95 / peak), rate)
        result["slug"] = slug
        (args.out / f"{slug}.json").write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)


_WORD = re.compile(r"[\wäöüß]+")


def words(text):
    return _WORD.findall(text.lower().replace("ß", "ss"))


def wer(reference, hypothesis):
    r, h = words(reference), words(hypothesis)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        previous, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            current = min(d[j] + 1, d[j - 1] + 1, previous + (r[i - 1] != h[j - 1]))
            previous, d[j] = d[j], current
    return d[len(h)], len(r)


def score(args):
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    sys.path.insert(0, str(ROOT / "src"))
    from tiny_voca.text_de import normalize_de
    asr = WhisperModel(args.asr_model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    texts = test_sentences()
    rows = []
    for summary in sorted(args.out.glob("*.json")):
        if summary.name == "results.json":
            continue
        result = json.loads(summary.read_text(encoding="utf-8"))
        errors = total = 0
        for n, text in enumerate(texts, 1):
            with wave.open(str(args.out / f"{result['slug']}-{n:02d}.wav")) as file:
                rate = file.getframerate()
                audio = np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.float32) / 32768
            audio16 = resample_poly(audio, 16000 // np.gcd(16000, rate), rate // np.gcd(16000, rate)).astype(np.float32)
            segments, _ = asr.transcribe(audio16, language="de", beam_size=5)
            heard = " ".join(s.text.strip() for s in segments)
            e, t = wer(normalize_de(text), normalize_de(heard))
            errors, total = errors + e, total + t
        result["wer_percent"] = round(100 * errors / total, 1)
        rows.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    (args.out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n| Model | Word errors | Text to audio | Model only |\n|---|---|---|---|")
    for r in rows:
        model_only = f"{r['model_only']:.0f}x" if "model_only" in r else ""
        print(f"| {r['label']} | {r['wer_percent']} % | {r['text_to_audio']:.0f}x | {model_only} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["synth", "score"])
    parser.add_argument("system", nargs="?", choices=["tiny", "piper", "apptor"])
    parser.add_argument("--model", type=Path, help="tiny: the .onnx file; piper: the voice .onnx; apptor: the model folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--asr-model", default="small")
    args = parser.parse_args()
    if args.action == "synth":
        if not args.system or not args.model:
            parser.error("synth needs a system and --model")
        synth(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
