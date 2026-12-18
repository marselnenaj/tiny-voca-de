"""Measure the AI-generated mark: detection rate on speech from the ONNX model, false alarms on audio without it.

    python scripts/check_watermark.py --onnx tiny-voca-de.onnx --texts sentences.txt --negatives clips/ [--mp3]

`tests/fixtures/mark-phrases-de.txt` holds the short phrases closest to the limit (one-word clips under 0.7 s can
still fall below the threshold; "Jetzt wenden." and "Jetzt weiter." are the shortest phrases tiny maps speaks).

Every line of --texts is spoken by every voice; with --mp3 each clip is also checked after an MP3 round trip at
64 kbit/s (needs ffmpeg). --negatives takes audio files or folders of them (human recordings, other TTS).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tiny_voca import watermark  # noqa: E402
from tiny_voca.text import phonemize  # noqa: E402

AUDIO = {".wav", ".flac", ".ogg", ".mp3"}


def mp3_round_trip(audio, rate):
    with tempfile.TemporaryDirectory() as folder:
        source, coded, back = (Path(folder) / name for name in ("a.wav", "a.mp3", "b.wav"))
        sf.write(source, audio, rate)
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", source, "-c:a", "libmp3lame", "-b:a", "64k", coded], stdin=subprocess.DEVNULL, check=True, timeout=60)
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", coded, back], stdin=subprocess.DEVNULL, check=True, timeout=60)
        return sf.read(back)


def summary(scores):
    s = np.array(scores)
    return {"files": len(s), "marked": int((s >= watermark.THRESHOLD).sum()), "min": round(float(s.min()), 1),
            "median": round(float(np.median(s)), 1), "max": round(float(s.max()), 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, nargs="+", required=True)
    parser.add_argument("--mp3", action="store_true")
    args = parser.parse_args()
    import onnxruntime as ort
    from tiny_voca.text import frontend, frontend_fingerprint, DE_REVISIONS, set_de_revision
    meta = json.loads(args.onnx.with_suffix(".json").read_text())
    if frontend() == "de" and meta.get("frontend") and meta["frontend"] != frontend_fingerprint():
        for rev in DE_REVISIONS:
            set_de_revision(rev)
            if frontend_fingerprint() == meta["frontend"]:
                break
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.onnx), opts, providers=["CPUExecutionProvider"])
    has_style = any(i.name == "style" for i in session.get_inputs())
    one = lambda value: np.array([value], np.float32)
    positive, coded, seconds = [], [], []
    for text in [line.strip() for line in args.texts.read_text(encoding="utf-8").splitlines() if line.strip()]:
        phones = phonemize(text)
        for voice in range(len(meta["voices"])):
            feed = {"tokens": np.array([phones.ids], np.int64), "stress": np.array([phones.stress], np.int64),
                    "voice": np.array([voice], np.int64), "speed": one(1), "pitch_shift": one(0), "pitch_range": one(1)}
            if has_style:
                feed["style"] = np.array([0], np.int64)
            audio = session.run(["audio"], feed)[0][0]
            seconds.append(len(audio) / meta["sample_rate"])
            positive.append(watermark.score(audio, meta["sample_rate"]))
            if args.mp3:
                coded.append(watermark.score(*mp3_round_trip(audio, meta["sample_rate"])))
    files = sorted(f for p in args.negatives for f in ([p] if p.is_file() else p.rglob("*")) if f.suffix.lower() in AUDIO)
    negative = [watermark.score(*sf.read(f)) for f in files]
    report = {"threshold": watermark.THRESHOLD, "speech_seconds": [round(min(seconds), 1), round(float(np.median(seconds)), 1), round(max(seconds), 1)],
              "marked_speech": summary(positive), "unmarked_audio": summary(negative)}
    if coded:
        report["marked_speech_after_mp3_64k"] = summary(coded)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
