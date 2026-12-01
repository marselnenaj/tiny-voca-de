# Train your own voice

This guide turns recordings of a voice into a tiny-voca-de model that speaks with it. It fine-tunes the released
model, so the voice learns German pronunciation from 104,333 steps of training it does not have to repeat.

You need one of two things:

- **Recordings of a real voice** (yours, or one you have written permission to use), with the text of every clip.
- **A designed voice.** Qwen3-TTS VoiceDesign makes a voice from a description, and a script records the 4,491
  training sentences with it. That is how `DE-F` and `DE-M` were made.

Both paths meet at step 3.

## What it takes

| | |
|---|---|
| Recordings | `DE-F` and `DE-M` had about 4 hours each (7.9 hours together after the checks). I have not measured how little is enough. Start with at least an hour of clean speech and listen to the result |
| Graphics card | Training and path B need a CUDA or ROCm build of PyTorch (install it first, from the selector on pytorch.org; `--device cuda` means either). The release was trained on a Radeon RX 6800 with 16 GB. If training runs out of memory, lower `--batch-frames` (default 9000) |
| Time | The release fine-tune ran 23,000 steps at about 0.72 steps per second, about 9 hours. Preparing and annotating take minutes |
| Disk | The feature files take about 4 GB per 10 hours of audio; a run folder about 100 MB plus 87 MB per kept checkpoint |

Preparing, annotating, speaking and exporting also run on the CPU; `annotate` and `train` default to the graphics
card, so pass `--device cpu` there. The voice design in path B needs the graphics card. Path A was checked end to
end on the CPU with a 60-clip voice. Run every command from the repository root.

## Setup

```bash
git clone https://github.com/marselnenaj/tiny-voca-de.git && cd tiny-voca-de
pip install -e '.[prepare,annotate,onnx]'          # add ,voice for path B
npm install                                        # the eSpeak NG build the model was trained on (Node.js 20+)
export TINY_VOCA_FRONTEND=de TINY_VOCA_ESPEAK=wasm
gh release download v0.1.1 --dir weights --pattern 'tiny-voca-de-train.pt'   # the training checkpoint, 29 MB
```

`tiny-voca-de-train.pt` is the training state of the release, with its discriminators: training continues from it
exactly where the release stopped. `tiny-voca-de.pt` is the model alone, made for speaking; training refuses it.

## 1. Name the voice

Copy the configuration and put your voice names into `speakers`. Nothing else in the file may change.

```bash
mkdir -p voices
python - <<'PY'
import json
config = json.load(open("configs/de/train.json"))
config["speakers"] = ["ANNA"]            # one or more names of your own
json.dump(config, open("voices/anna-config.json", "w"), indent=1)
PY
```

Use this file for every step below. The voice list only names the voices of the new model: voices are matched by
name, so `DE-F` and `DE-M` drop out unless they are listed (and then they need training data too, or they drift).

## 2A. Your recordings

Put them in a folder in the LJSpeech layout:

```
recordings/anna/
  metadata.csv        anna001|Hallo, schön dass du da bist.
  wavs/anna001.wav    any sample rate, mono or stereo; .flac, .ogg and .mp3 work too
```

- `metadata.csv` is UTF-8, one clip per line, no header row: `name|text`. The name may carry its extension
  (`anna001.wav`). A third column, if present, is used as the text instead (LJSpeech's normalized column).
- One sentence per clip, 1 to 20 seconds, one speaker, no music, no reverb, no clipping.
- The text exactly as spoken. Write numbers, times and abbreviations as words ("halb drei", not "14:30").
- Variety helps more than length. `voice-design/scripts.jsonl` has 4,491 sentences you can read from (column
  `text`): conversational lines plus a broad mix of German words.

## 2B. A designed voice

Describe the voice by its qualities only, never by a real person. Five takes per description land in
`voice-design/probe-out/`:

```bash
python voice-design/probe.py --voice anna "A woman in her forties with a low, calm voice, speaking relaxed \
conversational German, warm and a little amused. Close microphone, quiet room."
```

Pick the take you like best (`anna-3.wav` is the third line), copy it to `voice-design/references/`, and
describe it in `voices/anna-voices.json`. The key is the voice name from step 1; the text is what that take says,
from `probe-out/index.txt` (each run of `probe.py` rewrites it):

```json
{"ANNA": {"reference": "anna-3.wav", "text": "Hm, das hat nicht geklappt, die Datei ist gerade gesperrt."}}
```

Then record the training set with it. It runs in stages of 45 minutes, continues where it stopped and exits with
code 10 once every clip is done, so this loop runs it to the end:

```bash
while python voice-design/generate.py --root data/anna-synth --voices-file voices/anna-voices.json; do :; done
```

The loop also ends when the script fails, so check that `data/anna-synth/progress.json` says `"stage": "complete"`.
For the two release voices this made 10.3 hours of audio from the 4,491 sentences; the log prints how many seconds
of audio it makes per second, which tells you how long yours will take.

Whisper checks every clip and drops the ones that do not say their sentence (`data/anna-synth/review.jsonl`).

## 3. Prepare the features

```bash
python tools/prepare_de.py --config voices/anna-config.json --output data/anna-features \
  --folder ANNA=recordings/anna            # 2A; repeat --folder for more voices
# or  --synth data/anna-synth              # 2B; both in the same call for recorded and designed voices together
```

All voices of a run go into one call, so that a sentence spoken by two voices lands in the same split.

Every clip is resampled to 24 kHz, trimmed and set to the same loudness; pitch and the spectrum are stored.
Clips that clip, are too short or too long, or are spoken at an implausible rate land in `rejected.jsonl`. The
folder clips are split into train, validation and test by sentence.

## 4. Annotate

```bash
python -m tiny_voca.annotate --config voices/anna-config.json --features data/anna-features \
  --output data/anna-annotations --dataset-revision anna-1        # add --device cpu without a graphics card
```

`--dataset-revision` is a free label for this version of your data; it becomes part of the annotation identity.

This turns the text into phonemes and aligns them with the audio (wav2vec2, downloaded on the first run). Clips
whose alignment looks wrong are rejected with a reason in `<split>.rejected.jsonl`. For the release set that was
17 % of the clips. Far more than that usually means the text does not match what was said. On the CPU it took about
20 seconds per 60 clips.

## 5. Train

```bash
python -m tiny_voca.train --config voices/anna-config.json \
  --train data/anna-annotations/train.jsonl --validation data/anna-annotations/validation.jsonl \
  --output runs/anna --init-from weights/tiny-voca-de-train.pt --new-data --voice-init ANNA=DE-F \
  --steps 127333 --max-seconds 86400 --stop-file runs/anna/STOP
```

- `--voice-init ANNA=DE-F` starts the new voice from `DE-F` (or `DE-M`, whichever is closer). Without it, a new voice
  starts from the average of the two. Repeat it for every new voice: `--voice-init ANNA=DE-F --voice-init BEN=DE-M`.
- `--steps` counts from the start of the original training. The checkpoint is at step 104,333; 127,333 is the
  23,000 steps of the release fine-tune. I have not measured what other amounts of data need; listen along the way.
- `--max-seconds` ends a run after that many seconds (the default is one hour). It saves first.
- To stop, `touch runs/anna/STOP`. To continue later, delete `runs/anna/STOP` (otherwise the run stops again after
  one step) and run the same command with `--resume runs/anna/last.pt` in place of `--init-from ... --voice-init ...`.

Every 1,000 steps it saves `runs/anna/last.pt` (the full state) and `runs/anna/inference.pt` (the model alone),
and `metrics.jsonl` gets the validation numbers (`validation_predicted_mel` comes closest to how it will sound).
Listening decides.

## 6. Listen

Listen while it trains, any time `inference.pt` was written:

```bash
tiny-voca-speak --checkpoint runs/anna/inference.pt --voice ANNA \
  --text "Moment, ich schau kurz nach. Ah, da ist es ja." --output anna.wav
```

Fine-tuning shifts the voice step by step. Keep a copy of the `inference.pt` you like most; the last one is not
always the best.

## 7. Export

```bash
mkdir -p export
python -m tiny_voca.export --checkpoint runs/anna/inference.pt --output export/anna.onnx
```

This writes `export/anna.onnx` and `export/anna.json` (voice names and settings, next to the ONNX file, with the
same name). Use it as described under ONNX in the README; the voice index is `meta["voices"].index("ANNA")`. One
call reads one sentence; `tiny_voca.infer.sentences(text)` splits longer text the way the command line does.

## The mark stays on

Every model trained this way marks its speech as AI-generated, like the release (Article 50(2) of the EU AI Act;
`tiny-voca-check file.wav` finds it). If you publish a model or its audio, you are the provider. Only train voices
you have the right to use, and never make a voice pass as a real person who did not agree to it.

## When something fails

| Message | Cause |
|---|---|
| `this is a model exported for inference` | `--init-from` got `tiny-voca-de.pt`; it needs `tiny-voca-de-train.pt` or a run's `last.pt` |
| `checkpoint was trained with a different model configuration` | Something other than `speakers` differs from `configs/de/train.json`, or `--resume` was used with a changed voice list |
| `unknown speaker` (annotate), `VOICE=DIR` or `not in the configuration's speakers` (prepare) | A voice name (folder, voices file) is not in the configuration's `speakers` |
| `output directory is not empty` | A new run needs a new folder; to continue one, use `--resume` |
| `train/validation leakage` | The same sentence sits in both splits; prepare all voices in one `prepare_de.py` call |
| `only N different sentences` | Fewer than 20 different sentences in the folders |
