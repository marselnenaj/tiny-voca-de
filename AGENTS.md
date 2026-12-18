# AGENTS.md

Notes for coding agents (and people) working in this repository. Read this before changing code or running a
pipeline step.

## What this is

tiny-voca-de is a German text-to-speech model: 4.5 million parameters, a source-filter waveform generator instead
of a neural vocoder, about 270x real time on 4 CPU threads. It is a fork of
[tiny-voca](https://github.com/n4ze3m/tiny-voca) (English, Apache-2.0) with a German front end, German data tools
and two designed voices, `DE-F` and `DE-M`. Weights are not in git; they come from the GitHub releases.

## Where things are

| Path | What |
|---|---|
| `src/tiny_voca/` | The package. Upstream modules plus `text_de.py` (German text and eSpeak NG), `watermark.py` and `check.py` (the AI-generated mark) |
| `src/tiny_voca/spell_de.py`, `src/tiny_voca/respell_de.py` | German front end revision 2 (`TINY_VOCA_DE_REVISION=2`): every number, date and code in words; st/sp compounds eSpeak reads with s, English words (Denglisch) and sounds ("Hmm", "haha") respelled; about 600 more English words as phonemes in `denglisch_de.json`. Shared cases in `tests/fixtures/spell-de.json` and `respell-de.json` |
| `src/tiny_voca/train.py` | Training, resume (`--resume`) and branching/fine-tuning (`--init-from`, `--voice-init`) |
| `src/tiny_voca/annotate.py` | Phonemes and durations for prepared features (wav2vec2 forced alignment) |
| `src/tiny_voca/infer.py` | `tiny-voca-speak` and `speak_text`: text of any length to audio |
| `src/tiny_voca/stream.py` | `speak_stream` and `python -m tiny_voca.stream`: text arriving piece by piece (a language model) to audio piece by piece |
| `src/tiny_voca/lead_in.py` | The silence before the first sound (about 150 ms): cut to 100 ms on the first piece of an answer (stream, Wyoming), plain NumPy |
| `src/tiny_voca/textsplit.py` | Sentences, the final full stop, shorter pieces and the streaming `Chunker`; plain Python without torch |
| `src/tiny_voca/wyoming_server.py` | `tiny-voca-wyoming`: Wyoming server for Home Assistant, ONNX Runtime only, text streaming |
| `src/tiny_voca/export.py` | ONNX export; writes `<output>.onnx` and `<output>.json`; `--vocos` builds the post-filter into the graph (`VocosGraph`) |
| `src/tiny_voca/vocos.py` | Vocos post-filter: the commands use it by default when its release file (`tiny-voca-de-vocos*.pt`) lies next to the checkpoint, `--no-vocos` turns it off; adds the AI-generated mark in its own spectrum |
| `src/tiny_voca/model.py` | The network and the source-filter vocoder |
| `tools/prepare_de.py` | Audio to feature files: own recordings (`--folder`), the synthetic set (`--synth`), Thorsten-Voice, HUI |
| `voice-design/` | Designed voices with Qwen3-TTS: `probe.py` (describe), `generate.py` (record the set), `scripts.jsonl` (4,491 sentences), `references/` (the release voices' reference clips) |
| `scripts/` | Measurements and checks: `compare_de.py` (README numbers), `check_onnx_de.py`, `check_watermark.py`, `slim_checkpoint.py`, `readme_charts.py`; `export_sherpa.py` + `check_sherpa.py` (Piper-format model for sherpa-onnx 1.x / SherpaTTS on Android) |
| `configs/de/train.json` | The one configuration of the release. Every German step uses it, or a copy with other `speakers` |
| `docs/train-your-voice.md` | The step-by-step procedure for a new voice. Follow it for any "train/add/clone a voice" task |
| `docs/data-de.md` | Data sources, licences and processing of the release |
| `tests/` | unittest suite; `helpers.py` makes tiny synthetic data, no network or eSpeak needed for most tests |

Files under `docs/` without `-de` in their name, `scripts/generate_audio.py`, `scripts/build_text_v2.py` and
`scripts/check_onnx.py` belong to the English upstream model.

## The pipeline

```
recordings or voice-design/generate.py
  -> tools/prepare_de.py      features: 24 kHz audio, mel, pitch, energy      (CPU)
  -> python -m tiny_voca.annotate   phonemes + durations, rejects bad clips   (GPU or CPU)
  -> python -m tiny_voca.train      runs/<name>/last.pt, inference.pt          (GPU)
  -> tiny-voca-speak / python -m tiny_voca.export
```

The exact commands are in `docs/train-your-voice.md` (new voice) and the README (reproducing the release).

## Rules that are easy to break

- **Three kinds of checkpoint.** `last.pt` / `step-*.pt` are full training states (resume or branch).
  `inference.pt` and the release's `tiny-voca-de.pt` are the model alone (speak, export; training refuses them).
  `tiny-voca-de-train.pt` from the release is a slim training state without optimizer moments (branch only).
- **Only the voice list may change** between a checkpoint and a run branched from it. Everything else in the
  configuration must match `configs/de/train.json` exactly; the parameter budget is 5 million and training
  refuses more. Voices are matched by name; a new name starts from `--voice-init NEW=OLD` or the mean.
- **`--steps` is a total**, counted from the start of the original training (the release is at 104,333).
  `--max-seconds` defaults to 3600: a run saves and exits after an hour unless you raise it.
- **The front end is chosen at import time.** `TINY_VOCA_FRONTEND` defaults to `de` here; the German symbol table
  cannot be switched inside a running process. `TINY_VOCA_ESPEAK=wasm` (Node.js 20+, `npm install`) gives the
  phonemes the model was trained on; the default is the native library from `espeakng-loader`. Prepare, annotate
  and train with the same setting.
- **The German front end has revisions.** Revision 1 (`text_de.normalize_de`) is the v0.1 model's and the default;
  revision 2 adds `spell_de` and `respell_de`. Loaders pick the revision whose fingerprint matches the model
  (`infer.match_frontend`, `wyoming_server.OnnxVoice`). Annotate and train with `TINY_VOCA_DE_REVISION` set to the
  revision of the run. Any change to a rule or table of `spell_de` or `respell_de`, `denglisch_de.json` included, changes the fingerprint (raise
  their `VERSION`): a model trained before it no longer loads with it.
- **Splits are by sentence across all voices.** Training refuses a validation sentence that also occurs in train
  (`check_leakage`). Prepare all voices of a run in one `prepare_de.py` call.
- **Annotation directories are identities.** A changed front end, aligner setting or input needs a new
  `--output` directory; `--resume` only continues the same one.
- **`export` writes `<output>.json` next to the ONNX file.** Do not give a configuration file the same stem in
  the same folder; it gets overwritten.
- **The AI-generated mark must stay.** `infer.py` calls `synthesize(..., mark=True)`, `export.py` builds the mark
  into the ONNX graph, and `tests/test_watermark.py` checks both. `scripts/export_sherpa.py` wraps the released
  graph unchanged, and `scripts/check_sherpa.py` checks the mark in sherpa-onnx's output. `vocos.py` resynthesises the
  audio, so it adds the mark again before its inverse STFT; `tests/test_vocos.py` checks that. Every path takes the
  mark's level from `watermark.mark_gain` (louder for utterances under two seconds, so short replies with their
  leading silence cut stay detectable); a new path must too. It is the provider duty under Article 50(2) of
  the EU AI Act. Do not add an option to turn it off.
- **Defaults point at a GPU.** `train` and `annotate` default to `--device cuda` (also for ROCm builds). Pass
  `--device cpu` on machines without one. `voice-design/probe.py` and `generate.py` need the GPU (`cuda:0`).
- **"Cloud only" in upstream docstrings** (`annotate.py`, `prepare.py`, `evaluate.py`, some scripts) is tiny-voca's
  wording for "not run in CI". Everything runs locally.

## Tests

```bash
TINY_VOCA_FRONTEND=espeak PYTHONPATH=src:tests python -m unittest discover -s tests
```

This is what CI runs (`.github/workflows/tests.yml`, CPU only, with the `onnx` extra, `onnx`, `scipy` and
`npm ci`). The English front end is selected on purpose: the upstream tests use English symbols, and
`tests/test_german.py` starts its own child processes with `TINY_VOCA_FRONTEND=de`. A few tests skip without
espeak-ng or espeakng-loader. Every new code path gets a test there; keep them small enough for the CPU.

## Conventions

- An upstream file that is changed gets a first line `# Changed for tiny-voca-de: <what>. Original: tiny-voca by
  n4ze3m (Apache-2.0).` (Apache-2.0 section 4b). Update that line when the change grows.
- Numbers in the README are measured, with the script that measures them named next to them. Do not round them up
  or carry them over from other hardware.
- No machine-specific paths, user names or local notes in the repository.
- `*.pt`, `*.onnx`, `*.wav` and `data/`, `runs/` are ignored by git. Only the reference clips under
  `voice-design/references/` are committed audio.
- Documentation and code comments are in English; the model speaks German.
- Dependabot (`.github/dependabot.yml`) opens monthly grouped updates for GitHub Actions and Python. It leaves out
  `espeak-ng` (npm) and `espeakng-loader` on purpose: a new eSpeak NG build changes the phonemes the model reads.
  Patch and minor updates merge on their own once the `test` check passes
  (`.github/workflows/dependabot-automerge.yml`); major updates wait for review. Pushes to `main` by the owner
  bypass the required check.
