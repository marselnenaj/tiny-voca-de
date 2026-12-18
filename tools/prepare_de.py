"""Parallel acoustic preparation for German speech (same output format as
``tiny_voca.prepare``): your own recordings (--folder), the synthetic set from
voice-design/generate.py (--synth), Thorsten-Voice 2022.10 (HF parquet) and one
HUI speaker (zip from opendata.iisys.de).

Per clip: decode, mono, resample to 24 kHz (soxr high quality), trim leading and
trailing silence to 0.15 s, normalise loudness to -20 dBFS RMS with the peak
held below -1 dBFS, filter (1-20 s, speech rate, clipping, empty text), then the
upstream ``extract`` (log-mel, pYIN pitch, energy).

    python tools/prepare_de.py --config configs/de/train.json --output data/features --workers 28 \
        --thorsten data/raw/thorsten-2022.10 --hui data/raw/hui-hokuspokus/Hokuspokus_Clean.zip \
        --hui-hours 16
    python tools/prepare_de.py --config my-voice.json --output data/features --folder ANNA=recordings/anna

A --folder holds ``metadata.csv`` in the LJSpeech layout, one clip per line: ``name|text`` (a third column, the
normalized text, is used instead when present), with the audio as ``wavs/<name>.wav`` or ``<name>.<wav|flac|ogg|mp3>``
next to it. Write the text as it is spoken: "zwölf Uhr", not "12:00". The voice name must be in the configuration's
``speakers``. Folder clips are split into train, validation and test by sentence, across all folders, so the same
sentence read by two voices never sits on both sides.
"""

import argparse
import atexit
from collections import OrderedDict
import contextlib
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import zipfile

import numpy as np
import soundfile as sf

SPLIT_SIZES = {"validation": 120, "test": 80}   # per speaker
FOLDER_SPLITS = {"validation": (0.04, 120), "test": (0.03, 80)}   # share of the folder sentences, at most this many, at least 2
AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3")
# Short answers ("Hm.", "Ja.", "Okay?") are part of a conversation; training needs at least MIN_FRAMES (0.34 s).
MIN_SECONDS, MAX_SECONDS = 0.4, 20.0
# The speaking-rate check needs a few letters to mean anything; "Hm." or "Pfff." are sounds, not letters.
RATE_CHECK_LETTERS = 8
TARGET_RMS_DB, PEAK_DB = -20.0, -1.0
# pYIN pitch resolution in semitones. Upstream uses librosa's default 0.1; its dense
# Viterbi makes that about 12x slower (31 s vs 2.5 s for 15 s of speech), so this
# corpus uses 0.2 (20-cent bins). Recorded in features.json.
PYIN_RESOLUTION = 0.2


def thorsten_rows(folder, speaker):
    import pyarrow.parquet as pq
    for path in sorted(Path(folder).glob("*.parquet")):
        file = pq.ParquetFile(path)
        for batch in file.iter_batches(batch_size=64, columns=["audio", "id", "text", "comment", "style"]):
            for row in batch.to_pylist():
                if row.get("style") not in (None, "neutral"):
                    continue
                yield {"id": "thorsten-" + row["id"], "text": row["text"], "speaker": speaker, "audio": row["audio"]["bytes"],
                       "provenance": {"origin": "Thorsten-Voice TV-2022.10-Neutral", "source_license": "CC0-1.0",
                                      "source_url": "https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full",
                                      "source_id": row["id"], "comment": row.get("comment") or ""}}


def hui_rows(zip_path, speaker, hours, seed=7):
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        items = []
        for meta in sorted(n for n in names if n.endswith("metadata.csv")):
            base = meta.rsplit("/", 1)[0]
            for line in archive.read(meta).decode("utf-8").splitlines():
                parts = line.split("|")
                if len(parts) < 2:
                    continue
                wav = f"{base}/wavs/{parts[0]}.wav"
                if wav in names:
                    items.append((wav, parts[1].strip(), base))
        random.Random(seed).shuffle(items)
        budget = hours * 3600 if hours else math.inf
        used = 0.0
        for wav, text, base in items:
            if used >= budget:
                break
            info = archive.getinfo(wav)
            used += max(0.0, (info.file_size - 44) / (44100 * 2))  # 16-bit mono 44.1 kHz estimate
            yield {"id": "hui-" + wav.replace("/", "-")[:-4], "text": text, "speaker": speaker, "zip": str(zip_path), "member": wav,
                   "provenance": {"origin": "HUI-Audio-Corpus-German clean / " + base.split("/")[0], "source_license": "CC0-1.0",
                                  "source_url": "https://opendata.iisys.de/dataset/hui-audio-corpus-german/",
                                  "source_id": wav, "book": base}}


def synth_rows(root):
    """Synthetic set from voice-design/generate.py: accepted clips with their own split (by sentence)."""
    for line in (Path(root) / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        yield {"id": "synth-" + r["id"], "text": r["text"], "speaker": r["voice_id"], "file": str(Path(root) / r["audio"]),
               "split": r["split"],
               "provenance": {"origin": "synthetic: " + r["origin"], "teacher_model": r["teacher_model"],
                              "reference_audio": r["reference_audio"], "source_license": r["source_license"],
                              "source_url": r["source_url"], "source_id": r["text_id"], "category": r["category"]}}


def folder_rows(folder, speaker):
    """Clips of one voice from an LJSpeech-style folder (metadata.csv + audio)."""
    folder = Path(folder)
    metadata = folder / "metadata.csv"
    if not metadata.is_file():
        raise SystemExit(f"{metadata} is missing: one line per clip, name|text")
    for number, line in enumerate(metadata.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2 or not parts[0] or not parts[-1]:
            raise SystemExit(f"{metadata}:{number}: expected name|text, got {line!r}")
        name, text = parts[0], parts[2] if len(parts) > 2 and parts[2] else parts[1]
        stem = name[:-len(Path(name).suffix)] if Path(name).suffix.lower() in AUDIO_SUFFIXES else name
        candidates = [folder / name, folder / "wavs" / name] + [base / (stem + suffix) for base in (folder / "wavs", folder)
                                                                  for suffix in AUDIO_SUFFIXES]
        audio = next((path for path in candidates if path.is_file()), None)
        if audio is None:
            raise SystemExit(f"{metadata}:{number}: no audio for {name!r} (looked for wavs/{stem}.wav and {stem}.<wav|flac|ogg|mp3>)")
        yield {"id": f"{speaker}-{stem}", "text": text, "speaker": speaker, "file": str(audio),
               "provenance": {"origin": f"recordings: {folder.name}", "source_license": "own recordings", "source_id": name}}


def sentence_key(text):
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().lower().encode()).hexdigest()


def folder_splits(rows, fixed=None):
    """Split by sentence across all folders: the same text lands in the same split for every voice. ``fixed`` maps
    sentence keys to splits that are already decided (the synthetic set's), so a recorded sentence follows them."""
    fixed = fixed or {}
    texts = sorted({sentence_key(row["text"]) for row in rows})
    if len(texts) < 20:
        raise SystemExit(f"only {len(texts)} different sentences in the folders; at least 20 are needed (a few hundred to train)")
    order = {key: fixed[key] for key in texts if key in fixed}
    free = [key for key in texts if key not in fixed]
    position = 0
    for split, (share, cap) in FOLDER_SPLITS.items():
        count = max(0, min(cap, max(2, round(share * len(texts)))) - sum(value == split for value in order.values()))
        for key in free[position:position + count]:
            order[key] = split
        position += count
    for row in rows:
        yield row, order.get(sentence_key(row["text"]), "train")


_MAX_OPEN_ZIPS = 4
_zip_cache: OrderedDict[str, zipfile.ZipFile] = OrderedDict()


def close_zip_cache():
    while _zip_cache:
        _, archive = _zip_cache.popitem(last=False)
        try:
            archive.close()
        except Exception:
            pass


atexit.register(close_zip_cache)


def _open_zip(path):
    key = str(path)
    archive = _zip_cache.get(key)
    if archive is not None:
        _zip_cache.move_to_end(key)
        return archive
    while len(_zip_cache) >= _MAX_OPEN_ZIPS:
        _, oldest = _zip_cache.popitem(last=False)
        oldest.close()
    archive = zipfile.ZipFile(key)
    _zip_cache[key] = archive
    return archive


def load_audio(row):
    if "audio" in row:
        return sf.read(io.BytesIO(row["audio"]), dtype="float32", always_2d=True)
    if "file" in row:
        return sf.read(row["file"], dtype="float32", always_2d=True)
    archive = _open_zip(row["zip"])
    return sf.read(io.BytesIO(archive.read(row["member"])), dtype="float32", always_2d=True)


def condition(wave, rate, target):
    import librosa
    wave = wave.mean(axis=1)
    if rate != target:
        wave = librosa.resample(wave, orig_sr=rate, target_sr=target, res_type="soxr_hq")
    frame = 512
    _, (start, end) = librosa.effects.trim(wave, top_db=40, frame_length=frame, hop_length=128)
    pad = int(0.15 * target)
    wave = wave[max(0, start - pad): min(len(wave), end + pad)]
    rms = float(np.sqrt(np.mean(wave ** 2)) + 1e-9)
    wave = wave * (10 ** (TARGET_RMS_DB / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    limit = 10 ** (PEAK_DB / 20)
    if peak > limit:
        wave = wave * (limit / peak)
    return wave.astype(np.float32)


def work(job):
    import functools
    import librosa
    import torch
    from tiny_voca.config import Config
    from tiny_voca.prepare import MIN_FRAMES, extract
    if not getattr(librosa.pyin, "_tiny_voca_de", False):
        patched = functools.partial(librosa.pyin, resolution=PYIN_RESOLUTION)
        patched._tiny_voca_de = True
        librosa.pyin = patched
    row, split, output, config_dict = job
    c = Config.from_dict(config_dict)
    try:
        text = re.sub(r"\s+", " ", row["text"]).strip()
        if not text or not re.search(r"[A-Za-zÄÖÜäöüß]", text):
            raise ValueError("empty text")
        raw, rate = load_audio(row)
        if np.max(np.abs(raw)) >= 0.999 and np.mean(np.abs(raw) >= 0.999) > 1e-4:
            raise ValueError("clipped recording")
        wave = condition(raw, rate, c.sample_rate)
        seconds = len(wave) / c.sample_rate
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise ValueError(f"duration {seconds:.2f}s outside limits")
        letters = len(re.findall(r"[A-Za-zÄÖÜäöüß]", text))
        if letters >= RATE_CHECK_LETTERS and not 5 <= letters / seconds <= 25 or letters / seconds > 25:
            raise ValueError(f"implausible speaking rate {letters / seconds:.1f} letters/s")
        frames = math.ceil(len(wave) / c.hop)
        if not MIN_FRAMES <= frames <= c.max_frames:
            raise ValueError("frames outside admission limits")
        sample = extract(wave, c)
        sample.update(speaker=c.speakers.index(row["speaker"]))   # informative only: training maps voices by name
        name = hashlib.sha256(row["id"].encode()).hexdigest() + ".pt"
        target = Path(output) / split / name
        torch.save(sample, str(target) + ".tmp")
        os.replace(str(target) + ".tmp", target)
        return {"ok": True, "entry": {"id": row["id"], "path": f"{split}/{name}", "acoustic": c.acoustic_fingerprint,
                                      "text_hash": hashlib.sha256(text.encode()).hexdigest(), "text": text,
                                      "speaker": row["speaker"], "source_file": row["provenance"]["origin"], "frames": frames,
                                      "provenance": row["provenance"]}}
    except Exception as error:  # noqa: BLE001 - every bad clip becomes a reject record
        return {"ok": False, "reject": {"id": row["id"], "split": split, "reason": f"{type(error).__name__}: {error}"}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--thorsten", type=Path)
    parser.add_argument("--hui", type=Path)
    parser.add_argument("--hui-hours", type=float, default=16)
    parser.add_argument("--synth", type=Path, help="Root of the synthetic set (manifest.jsonl, audio/); keeps its splits")
    parser.add_argument("--folder", action="append", default=[], metavar="VOICE=DIR",
                        help="Recordings of one voice: DIR/metadata.csv (name|text) and the audio. Repeatable")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, help="Rows per speaker (smoke test)")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    from tiny_voca.config import Config
    c = Config.from_dict(json.loads(args.config.read_text()))
    rows = []
    if args.hui or args.thorsten:
        if len(c.speakers) < 2:
            raise SystemExit("--hui and --thorsten fill the first two voices of the configuration")
        f_name, m_name = c.speakers[:2]
        if args.hui:
            rows.append(list(hui_rows(args.hui, f_name, args.hui_hours)))
        if args.thorsten:
            rows.append(list(thorsten_rows(args.thorsten, m_name)))
    jobs = []
    if args.synth:
        synthetic = list(synth_rows(args.synth))
        unknown = sorted({row["speaker"] for row in synthetic} - set(c.speakers))
        if unknown:
            raise SystemExit(f"--synth has voices {unknown} that are not in the configuration's speakers ({', '.join(c.speakers)})")
        jobs += [(row, row["split"], str(args.output), c.to_dict()) for row in synthetic]
    folder_voices = []
    for pair in args.folder:
        voice, _, folder = pair.partition("=")
        if not folder or voice not in c.speakers:
            raise SystemExit(f"--folder {pair!r}: expected VOICE=DIR with VOICE one of the configuration's speakers "
                             f"({', '.join(c.speakers)})")
        folder_voices += list(folder_rows(folder, voice))
    if folder_voices:
        fixed = {sentence_key(row["text"]): split for row, split, _, _ in jobs}   # --synth rows keep their splits
        jobs += [(row, split, str(args.output), c.to_dict()) for row, split in folder_splits(folder_voices, fixed)]
    if not jobs and not rows:
        parser.error("nothing to prepare: give --folder, --synth, --thorsten or --hui")
    for group in rows:
        random.Random(11).shuffle(group)
        if args.limit:
            group = group[: args.limit]
        cut_v, cut_t = SPLIT_SIZES["validation"], SPLIT_SIZES["validation"] + SPLIT_SIZES["test"]
        if args.limit:
            cut_v, cut_t = max(2, args.limit // 20), max(4, args.limit // 10)
        for index, row in enumerate(group):
            split = "validation" if index < cut_v else "test" if index < cut_t else "train"
            jobs.append((row, split, str(args.output), c.to_dict()))
    del rows
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        (args.output / split).mkdir(exist_ok=True)
    (args.output / "features.json").write_text(json.dumps({"fingerprint": c.acoustic_fingerprint, "fields": c.acoustic_config,
        "pyin_resolution": PYIN_RESOLUTION, "loudness": {"rms_db": TARGET_RMS_DB, "peak_db": PEAK_DB}, "trim_top_db": 40}))
    print("features.json written", flush=True)
    counts = {s: [0, 0] for s in ("train", "validation", "test")}
    keys = {s: 0 for s in ("train", "validation", "test")}
    context = mp.get_context("spawn")
    with contextlib.ExitStack() as stack:
        streams = {
            s: stack.enter_context((args.output / f"{s}.jsonl").open("w", encoding="utf-8"))
            for s in ("train", "validation", "test")
        }
        rejects = stack.enter_context((args.output / "rejected.jsonl").open("w", encoding="utf-8"))
        with context.Pool(args.workers, maxtasksperchild=400) as pool:
            for done, result in enumerate(pool.imap_unordered(work, jobs, chunksize=4), 1):
                if result["ok"]:
                    entry = result["entry"]
                    split = entry["path"].split("/")[0]
                    entry = {"record_key": f"0:{keys[split]}", **entry}
                    keys[split] += 1
                    streams[split].write(json.dumps(entry, ensure_ascii=False) + "\n")
                    counts[split][0] += 1
                else:
                    rejects.write(json.dumps(result["reject"], ensure_ascii=False) + "\n")
                    counts[result["reject"]["split"]][1] += 1
                if done % 500 == 0:
                    print(json.dumps({"done": done, "of": len(jobs), "counts": counts}), flush=True)
    for split in ("train", "validation", "test"):
        accepted, rejected = counts[split]
        (args.output / f"{split}.preparation.json").write_text(json.dumps(
            {"identity": {"acoustic": c.acoustic_fingerprint, "tool": "tools/prepare_de.py", "speakers": list(c.speakers)},
             "complete": True, "accepted": accepted, "rejected": rejected}))
    print(json.dumps({"finished": True, "counts": counts}), flush=True)


if __name__ == "__main__":
    main()
