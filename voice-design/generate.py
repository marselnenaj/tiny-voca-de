"""Synthetic German recordings for tiny-voca, in stages. Adapted from scripts/generate_audio.py.

Same recipe as the English set: Qwen3-TTS 1.7B Base clones one fixed reference clip per voice
(designed with Qwen3-TTS VoiceDesign, see probe.py), batches of eight, Whisper screening, one
retry, peak normalisation to 0.95. German changes: multilingual Whisper small with language "de",
texts compared in their spoken form (spoken.words_de), 20 % word error limit (German small is
weaker than small.en), and batches come from shuffled rounds so a partial set covers every kind.

One run is one stage: it stops after --stage-minutes (or on <root>/STOP) and exits, so the
graphics memory is handed back; run it again to continue. Exit code 0 = stage done, more to do;
10 = everything generated. Resumable through <root>/state.sqlite.
Output: <root>/audio/<id>.flac, <root>/manifest.jsonl (accepted), <root>/review.jsonl, progress.json.

Your own voice: pick a take from probe.py and describe it in a JSON file, then pass --voices-file:
    {"ANNA": {"reference": "anna-3.wav", "text": "the exact words spoken in anna-3.wav"}}
Reference paths are relative to --references (default voice-design/references).
"""
import os

os.environ["PYTORCH_HIP_ALLOC_CONF"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"] = \
    "garbage_collection_threshold:0.7,max_split_size_mb:256"

import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sqlite3  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from spoken import words_de  # noqa: E402

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
# Reference clips: one VoiceDesign take per voice (probe.py), with the text it speaks.
VOICES = {
    "DE-F": ("f-dry-5.wav", "Moment, ich schau kurz nach. Ah, da ist es ja."),
    "DE-M": ("m-warm-2.wav", "Fertig. Die Headline ist jetzt größer und steht auf zwei Zeilen. Soll sie auch fetter werden?"),
}
MAX_WER = 0.20


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scripts", type=Path, default=HERE / "scripts.jsonl")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=HERE / "references")
    parser.add_argument("--stage-minutes", type=float, default=45)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Only the first N sentences (probe)")
    parser.add_argument("--voices-file", type=Path, help='JSON {"NAME": {"reference": "clip.wav", "text": "its words"}} '
                        "instead of the two built-in voices")
    parser.add_argument("--voices", help="Comma-separated subset of the voices (default: all)")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--vram-fraction", type=float, default=0.60)
    args = parser.parse_args()
    if args.voices_file:
        VOICES.clear()
        VOICES.update({name: (value["reference"], value["text"])
                       for name, value in json.loads(args.voices_file.read_text(encoding="utf-8")).items()})
    for name, (reference, _) in VOICES.items():
        if not (args.references / reference).is_file():
            parser.error(f"reference clip of {name} not found: {args.references / reference}")
    from faster_whisper import WhisperModel
    from jiwer import wer
    from qwen_tts import Qwen3TTSModel
    from scipy.signal import resample_poly

    started = time.time()
    audio = args.root / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.root / "state.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS clips(id TEXT PRIMARY KEY, status TEXT, attempts INTEGER, payload TEXT)")
    db.commit()
    rows = [json.loads(line) for line in args.scripts.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:args.limit]
    voices = args.voices.split(",") if args.voices else list(VOICES)
    if set(voices) - set(VOICES):
        parser.error(f"unknown voices {sorted(set(voices) - set(VOICES))}; known: {', '.join(VOICES)}")
    # Rounds keep their order; inside a round, similar lengths share a batch (less padding).
    rows.sort(key=lambda r: (r["round"], r["character_count"]))
    jobs = [{"id": f"{row['id']}_{voice}", "voice": voice, "row": row} for row in rows for voice in voices]

    def stage_over():
        return (args.root / "STOP").exists() or time.time() - started > args.stage_minutes * 60

    def report(stage):
        counts = dict(db.execute("SELECT status, count(*) FROM clips GROUP BY status").fetchall())
        hours = sum(json.loads(p)["duration_seconds"] for (p,) in
                    db.execute("SELECT payload FROM clips WHERE status='accepted'")) / 3600
        value = {"stage": stage, "target_clips": len(jobs), "counts": counts, "accepted_audio_hours": round(hours, 3),
                 "elapsed_seconds_this_run": round(time.time() - started), "updated": time.time()}
        temporary = args.root / "progress.json.tmp"
        temporary.write_text(json.dumps(value, indent=2))
        os.replace(temporary, args.root / "progress.json")
        print(json.dumps(value), flush=True)

    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.set_num_threads(4)
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    prompts = {v: model.create_voice_clone_prompt(ref_audio=str(args.references / VOICES[v][0]), ref_text=VOICES[v][1],
                                                  x_vector_only_mode=False)[0] for v in voices}
    asr = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    futures = []
    speed = {"audio": 0.0, "seconds": 0.0}

    def analyze(batch, waves, rate, attempt, seed, batch_id, seconds):
        records = []
        for job, wave in zip(batch, waves):
            row, w = job["row"], np.asarray(wave)
            duration, peak, reasons = len(w) / rate, float(np.max(np.abs(w))) if len(w) else 0.0, []
            if not np.isfinite(w).all() or peak < 1e-5:
                reasons.append("invalid_or_silent_audio")
            if duration < 0.5 or duration > 30:
                reasons.append("duration")
            if duration > 0 and not 0.5 <= row["word_count"] / duration <= 6:
                reasons.append("speaking_rate")
            if len(w) and float(np.mean(np.abs(w) < 1e-4)) > 0.8:
                reasons.append("excessive_silence")
            transcript, error = "", 1.0
            if not reasons:
                segments, _ = asr.transcribe(resample_poly(w.astype("float32"), 2, 3), language="de", beam_size=3,
                                             condition_on_previous_text=False)
                transcript = " ".join(s.text.strip() for s in segments)
                error = wer(" ".join(words_de(row["text"])), " ".join(words_de(transcript)) or "<empty>")
                if error > MAX_WER:
                    reasons.append("asr_mismatch")
            if np.isfinite(w).all() and peak > 0:
                sf.write(audio / (job["id"] + ".flac"), w * (0.95 / peak), rate, subtype="PCM_16")
            payload = {"id": job["id"], "text_id": row["id"], "voice_id": job["voice"], "speaker": job["voice"],
                       "text": row["text"], "written": row["written"], "split": row["split"], "category": row["category"],
                       "origin": row["origin"], "source_id": row["source_id"], "source_license": row["source_license"],
                       "source_url": row["source_url"], "teacher_model": MODEL, "reference_audio": VOICES[job["voice"]][0],
                       "audio": f"audio/{job['id']}.flac", "duration_seconds": round(duration, 3), "generation_seed": seed,
                       "generation_batch": batch_id, "attempt": attempt, "generation_seconds": seconds,
                       "asr_transcript": transcript, "normalized_wer": round(float(error), 4), "review_reasons": reasons}
            records.append((job["id"], "review" if reasons else "accepted", attempt, json.dumps(payload, ensure_ascii=False)))
        return records

    def collect(future):
        db.executemany("INSERT INTO clips(id, status, attempts, payload) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                       "status=excluded.status, attempts=excluded.attempts, payload=excluded.payload", future.result())
        db.commit()

    def generate(batch, attempt, batch_id):
        seed = args.seed + batch_id + attempt * 100000
        torch.manual_seed(seed)
        start = time.time()
        try:
            waves, rate = model.generate_voice_clone(text=[j["row"]["text"] for j in batch], language=["German"] * len(batch),
                                                     voice_clone_prompt=[prompts[j["voice"]] for j in batch], max_new_tokens=600)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            middle = len(batch) // 2
            generate(batch[:middle], attempt, batch_id)
            generate(batch[middle:], attempt, batch_id + 50000)
            return
        seconds = time.time() - start
        made = sum(len(w) for w in waves) / rate
        speed["audio"] += made
        speed["seconds"] += seconds
        print(f"batch {batch_id} x{len(batch)}: {made:.1f} s audio in {seconds:.1f} s "
              f"(running {speed['audio'] / max(speed['seconds'], 1e-9):.2f} s audio per s)", flush=True)
        futures.append(pool.submit(analyze, batch, waves, rate, attempt, seed, batch_id, round(seconds, 3)))
        if len(futures) >= 2:
            collect(futures.pop(0))

    stopped = False
    for attempt in (1, 2):
        existing = {uid: (status, n) for uid, status, n in db.execute("SELECT id, status, attempts FROM clips")}
        pending = [j for j in jobs if (attempt == 1 and j["id"] not in existing)
                   or (attempt == 2 and j["id"] in existing and existing[j["id"]][0] == "review" and existing[j["id"]][1] < 2)]
        size = args.batch if attempt == 1 else 1
        for start in range(0, len(pending), size):
            if stage_over():
                stopped = True
                break
            # Batch ids from the job position, so a resumed stage gets the same seeds as an unbroken run.
            first = jobs.index(pending[start]) if attempt == 1 else 20000 + start
            generate(pending[start:start + size], attempt, first)
            if (start // size) % 16 == 15:
                report("generating")
        while futures:
            collect(futures.pop(0))
        if stopped:
            break
    pool.shutdown(wait=True)
    accepted = [json.loads(p) for (p,) in db.execute("SELECT payload FROM clips WHERE status='accepted' ORDER BY id")]
    (args.root / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted),
                                              encoding="utf-8")
    (args.root / "review.jsonl").write_text("".join(p + "\n" for (p,) in db.execute(
        "SELECT payload FROM clips WHERE status!='accepted' ORDER BY id")), encoding="utf-8")
    report("paused" if stopped else "complete")
    sys.exit(0 if stopped else 10)


if __name__ == "__main__":
    main()
