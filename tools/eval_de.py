"""German checkpoint evaluation: the voice-shootout sentences as Ogg files for
listening, plus a Whisper round trip (faster-whisper small, German) for WER.

    TINY_VOCA_FRONTEND=de python tools/eval_de.py --checkpoint runs/de/inference.pt \
        --out eval-audio --report runs/de/eval

Writes <out>/de-tinyvoca-<step>-<voice>-<n>.ogg (n = shootout sentence 1-3),
<out>/de-tinyvoca-<step>-<voice>-denglisch-<n>.ogg (sentences with English words) and
<report>/eval-<step>.json. With --watch it waits for new numbered checkpoints
(step-*.pt) in a run directory and evaluates each once.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("TINY_VOCA_FRONTEND", "de")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from tiny_voca.infer import load_model, speak_text  # noqa: E402

SHOOTOUT = (
    "Mach ich, ich vergrößere die Überschrift.",
    "Fertig. Die Headline ist jetzt größer und steht auf zwei Zeilen. Soll sie auch fetter werden?",
    "Hm, das hat nicht geklappt, die Datei ist gerade gesperrt.",
)
# Not in either corpus: numbers, dates, abbreviations, English loan words.
EXTRA = (
    "Am 24. November um 14:30 Uhr beginnt die Besprechung.",
    "Das kostet ungefähr 1.250 Euro, also z. B. zwölf Prozent mehr als letztes Jahr.",
    "Ich habe die Farben angepasst und den Abstand zwischen den Karten verdoppelt.",
    "Möchtest du, dass ich auch die mobile Ansicht überarbeite?",
    "Die Schrift ist jetzt etwas schmaler, damit der Titel in eine Zeile passt.",
)

# English words in German sentences (front end revision 2); scored apart so wer_by_voice stays comparable.
DENGLISCH = (
    "Die Headline im Header ist zu groß, und der Footer braucht mehr Padding.",
    "Beim Hover wird die Card heller, im Darkmode bleibt der Background dunkel.",
    "Ich habe das Mockup gestern gelauncht und den Link im Chat geshared.",
    "Das Update kommt nach dem Meeting, das Feedback war echt nice.",
)

_WORD = re.compile(r"[\wäöüß]+")


def words(text):
    from tiny_voca.text_de import normalize_de
    return _WORD.findall(normalize_de(text).lower().replace("ß", "ss"))


def wer(reference, hypothesis):
    r, h = words(reference), words(hypothesis)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        previous, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            current = min(d[j] + 1, d[j - 1] + 1, previous + (r[i - 1] != h[j - 1]))
            previous, d[j] = d[j], current
    return d[len(h)] / max(len(r), 1)


def to_ogg(wave, rate, path):
    with tempfile.NamedTemporaryFile(suffix=".wav") as temporary:
        sf.write(temporary.name, wave, rate, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", temporary.name, "-c:a", "libopus", "-b:a", "48k", str(path)], check=True, timeout=60)


def evaluate(checkpoint, out, report, asr, device="cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    step = int(state.get("step") or 0)
    model = load_model(checkpoint, device)
    rate = model.config.sample_rate
    results = []
    for voice in model.config.speakers:
        for group, texts in (("shootout", SHOOTOUT), ("extra", EXTRA), ("denglisch", DENGLISCH)):
            for number, text in enumerate(texts, 1):
                started = time.perf_counter()
                with torch.no_grad():
                    wave, _ = speak_text(model, text, voice, seed=number)
                seconds = time.perf_counter() - started
                wave = wave.numpy()
                record = {"voice": voice, "group": group, "n": number, "text": text,
                          "audio_seconds": round(len(wave) / rate, 2), "rtf": round(seconds / max(len(wave) / rate, 1e-6), 4)}
                if group in ("shootout", "denglisch"):
                    suffix = "" if group == "shootout" else "-denglisch"
                    name = f"de-tinyvoca-{step}-{voice.lower()}{suffix}-{number}.ogg"
                    to_ogg(wave, rate, Path(out) / name)
                    record["file"] = name
                if asr is not None:
                    from scipy.signal import resample_poly
                    audio16 = resample_poly(wave, 2, 3).astype(np.float32)
                    segments, _ = asr.transcribe(audio16, language="de", beam_size=5)
                    record["asr"] = " ".join(s.text.strip() for s in segments)
                    record["wer"] = round(wer(text, record["asr"]), 4)
                results.append(record)
    summary = {}
    for voice in model.config.speakers:
        scored = [r["wer"] for r in results if r["voice"] == voice and "wer" in r and r["group"] != "denglisch"]
        summary[voice] = round(float(np.mean(scored)), 4) if scored else None
    english = {}
    for voice in model.config.speakers:
        scored = [r["wer"] for r in results if r["voice"] == voice and "wer" in r and r["group"] == "denglisch"]
        english[voice] = round(float(np.mean(scored)), 4) if scored else None
    output = {"checkpoint": str(checkpoint), "step": step, "wer_by_voice": summary, "wer_denglisch_by_voice": english,
              "samples": results}
    Path(report).mkdir(parents=True, exist_ok=True)
    (Path(report) / f"eval-{step}.json").write_text(json.dumps(output, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"step": step, "wer_by_voice": summary, "wer_denglisch_by_voice": english}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, help="An inference.pt / step checkpoint")
    parser.add_argument("--watch", type=Path, help="Run directory: evaluate each new step-*.pt (and inference.pt every --every steps)")
    parser.add_argument("--every", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=Path("eval-audio"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--asr-model", default="small")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asr = None
    if not args.no_asr:
        from faster_whisper import WhisperModel
        asr = WhisperModel(args.asr_model, device="cpu", compute_type="int8", cpu_threads=4)
    torch.set_num_threads(4)
    if args.checkpoint:
        evaluate(args.checkpoint, args.out, args.report, asr)
        return
    done = {p.stem for p in args.report.glob("eval-*.json")}
    while True:
        # inference.pt is rewritten at every save; evaluate it at each --every step boundary.
        candidate = args.watch / "inference.pt"
        if candidate.exists():
            try:
                step = int(torch.load(candidate, map_location="cpu", weights_only=True).get("step") or 0)
            except Exception:  # noqa: BLE001 - being rewritten
                step = 0
            if step and step % args.every == 0 and f"eval-{step}" not in done:
                try:
                    evaluate(candidate, args.out, args.report, asr)
                    done.add(f"eval-{step}")
                except Exception as error:  # noqa: BLE001
                    print(json.dumps({"step": step, "error": repr(error)}), file=sys.stderr, flush=True)
        if (args.watch / "FINISHED").exists():
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
