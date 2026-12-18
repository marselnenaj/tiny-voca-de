# tiny-voca-de

**A German text-to-speech model in 19.7 MB that speaks 260× faster than real time on a CPU — with 10 emotions, streaming barge-in, and zero neural vocoder.**

Two voices (`DE-F`, `DE-M`), 4.5 million parameters, no GPU and no cloud. Trained from scratch on clean studio conversation with continuous Praat pitch tracking so it sounds warm and natural — without Vocos and without metallic coloration.

Ein deutsches Text-to-Speech-Modell in 19,7 MB, auf der CPU 260-mal schneller als Echtzeit, komplett ohne Grafikkarte, ohne Cloud und ohne Zusatz-Vocoder — mit 10 Emotionen, Streaming + Barge-in und sauberem Denglisch.

[![tiny-voca-de v0.1 vs v0.2: 19.7 MB Plain ONNX, 0 Vocos, 10 emotions](docs/img/demo.png)](https://github.com/marselnenaj/tiny-voca-de/releases/download/v0.2.0/tiny-voca-de-v01-vs-v02.mp4)

Listen: [v0.1 vs v0.2 comparison & emotion dialog video](https://github.com/marselnenaj/tiny-voca-de/releases/download/v0.2.0/tiny-voca-de-v01-vs-v02.mp4) ·
[`DE-F` sample](https://github.com/marselnenaj/tiny-voca-de/releases/download/v0.2.0/sample-DE-F.wav) ·
[`DE-M` sample](https://github.com/marselnenaj/tiny-voca-de/releases/download/v0.2.0/sample-DE-M.wav)

| | tiny-voca-de v0.2 | Piper medium |
|---|---|---|
| Size | **19.7 MB for both voices + 10 emotions** | 63 MB per voice |
| Text to audio, 4 CPU threads | **260× real time** (`14 ms/sentence`) | 58× |
| Text to audio, 1 CPU core | **119× real time** | 20× |
| Streaming TTFA + mid-sentence barge-in | **17.3 ms** (`20 ms` frames, `10 ms` fade-out) | — |
| Parameters | **4.5 million** (0 Vocos) | ~16 million |
| Word errors (Whisper small, unseen sentences) | **5.7–6.8 %** | 8.5–10.8 % |
| EU AI Act Art. 50(2) watermark | **28/28** raw & after 64k MP3 (`0` FP) | — |

## Quick start

```bash
git clone https://github.com/marselnenaj/tiny-voca-de.git
cd tiny-voca-de
pip install -e .
gh release download v0.2.0 --dir weights --pattern 'tiny-voca-de.*'   # or get the files from the Releases page

tiny-voca-speak --checkpoint weights/tiny-voca-de.pt --voice DE-F \
  --text "Das Update kommt nach dem Meeting um 14:30 Uhr, und das Feedback zum neuen Design war echt nice!" --output hallo.wav

# Expressive styles & curated vocalizations (zero extra compute cost):
tiny-voca-speak --checkpoint weights/tiny-voca-de.pt --voice DE-F --style excited \
  --text "Oh wow, schau dir das an! Wir haben es tatsächlich geschafft!" --output excited.wav
tiny-voca-speak --checkpoint weights/tiny-voca-de.pt --voice DE-F \
  --text "[warm] [puh] Endlich geschafft, alles läuft wieder stabil!" --output warm.wav
```

You can paste text of any length; it is read sentence by sentence. Numbers, dates, times, units, English loanwords
(*Update, Meeting, Feedback, Design, Megabyte, offline, clever*), and tech initialisms (*CPU, GPU, API, TTS, KI, ONNX*)
are normalized cleanly before phonemization.

### Emotions & vocalizations (v0.2.0)

v0.2.0 adds **10 conversational styles** (`warm`, `happy`, `excited`, `amused`, `empathetic`, `sad`, `surprised`, `thinking`, `serious`, `annoyed`, plus `neutral`) and **3 curated human vocalizations** (`<laugh>` / `[lacht]`, `<relief>` / `[puh]`, `<uhm>` / `[ähm]`) directly inside the same 4.5M-parameter network at **zero extra latency**. Pass `--style <name>` or put inline tags like `[begeistert]`, `[traurig]`, `[genervt]`, `[lacht]`, `[puh]`, `[ähm]` in the text.

### What changed in v0.2.0 (why no Vocos is needed anymore)

- **Trained from scratch on clean studio speech:** 24,000 balanced pure studio clips (`DE-F` & `DE-M`, 23.5 h, zero reverb/audiobook leftovers) trained from step 0 with the full two-phase GAN schedule (`0 → 120k @ 0.7`, `120k → 180k @ 6.0`) so the tiny source-filter vocoder properly learns natural glottal phase dispersion (`cep_anti`) instead of buzzing metallically.
- **Continuous Praat F0/voicing:** Replaced 0.2-semitone quantized pYIN with continuous float32 Praat pitch tracking (`praat-parselmouth`), eliminating pitch staircases and raising validation voicing accuracy to `96.7 %`.
- **Clean expressive fine-tune (0 % self-distill):** 25,000 steps (`180k → 205k`) mixing 77 % clean neutral base with 23 % real Qwen3-TTS emotional studio clips — keeping neutral studio-clean while adding 10 emotions and 3 natural vocalizations.
- **Streaming & instant barge-in:** Low-latency `20 ms` frame streaming with click-free `10 ms` raised-cosine fade-out on mid-sentence interruption (`tiny_voca.infer.speak_stream(..., cancel=event)`, `examples/barge_in_demo.py`).

## How it compares

Every model read the same 30 sentences, none of which were in tiny-voca-de's training, on one desktop CPU with
ONNX Runtime 1.32. Speed is seconds of audio per second of compute, from the text string to the finished
waveform. Whisper small (German) then transcribed every clip to count the word errors.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/compare-dark.svg">
  <img alt="tiny-voca-de compared with apptor-tiny-tts and Piper medium: speed on 4 threads and 1 core, model files, word errors" src="docs/img/compare-light.svg" width="864">
</picture>

The chart averages each model's two voices. Here is every voice on its own, with the speed of the model alone
(phonemes prepared beforehand) as an extra column:

| Model | Model files | Voices | Word errors | Text to audio, 4 threads | Model only, 4 threads | Text to audio, 1 core |
|---|---|---|---|---|---|---|
| **tiny-voca-de** `DE-F` | 19.5 MB | 2 per file | 5.4 % | **269x** | **280x** | **124x** |
| **tiny-voca-de** `DE-M` | | | 5.4 % | **270x** | **276x** | **124x** |
| [apptor-tiny-tts](https://huggingface.co/apptor/apptor-tiny-tts) `F2`, with Vocos | 50.5 MB | 2 per file | 7.4 % | 108x | 109x | 47x |
| apptor-tiny-tts `M2`, with Vocos | | | 5.7 % | 108x | 109x | 48x |
| apptor-tiny-tts `F2`, without Vocos | 33.8 MB | | 7.1 % | 173x | 178x | 89x |
| apptor-tiny-tts `M2`, without Vocos | | | 4.5 % | 178x | 181x | 91x |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) `de_DE-thorsten-medium` | 63.2 MB | 1 per file | 8.5 % | 58x | 58x | 20x |
| Piper `de_DE-kerstin-medium` | 63.2 MB | 1 per file | 10.8 % | 59x | 59x | 21x |

A typical sentence takes tiny-voca-de about 14 ms. A few things to keep in mind when you read this:

- The test sentences are conversational, which is what tiny-voca-de was trained for. None of the models had seen
  them before.
- Whisper makes mistakes of its own. Take the word errors as "almost every word comes through" and treat a
  difference of one or two points as noise. They also say nothing about how natural a voice sounds; the video
  does.
- The model files of tiny-voca-de do not include eSpeak NG, which turns text into phonemes and adds about 21 MB
  through `espeakng-loader` (see [Phonemes](#phonemes)). apptor's figure includes its own letter-to-sound model
  and, if used, the Vocos filter. Piper's figure is one voice and leaves out its bundled eSpeak NG.

[`scripts/compare_de.py`](scripts/compare_de.py) reproduces the numbers (`--threads 1` for one core), and
[`scripts/readme_charts.py`](scripts/readme_charts.py) draws the charts.

## Why it is fast

- **It is small.** 4.5 million parameters. Going by its file size, a Piper medium voice has more than three
  times as many.
- **No second network for the sound.** Like tiny-voca, it builds the waveform the way a voice does, from pitch,
  noise and a learned filter, instead of running a neural vocoder after the model.
- **A graph shaped for the CPU.** The ONNX export runs one sentence without padding or masks, makes every linear
  layer a single matrix product and writes the Fourier transforms as matrix products too
  ([`src/tiny_voca/export.py`](src/tiny_voca/export.py)). [`scripts/check_onnx_de.py`](scripts/check_onnx_de.py)
  checks that its output matches the PyTorch model.
- **Phonemes without a detour.** eSpeak NG stays loaded as a library and needs about 0.05 ms per phrase. As
  WebAssembly in a separate Node.js process it needed about 20 ms per phrase and held text to audio at 55x.

## Why it exists

I came across [tiny-voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m, an English model with only
4.5 million parameters, and was surprised how natural something that small can sound. I wanted the same in
German. The local German voices I knew all sound a little as if they were reading from a book, and I wanted one
you can actually talk with. I need it for the voice calls in Bogen.

## How it was made

1. **German from scratch.** I replaced tiny-voca's English phoneme table with a German one (eSpeak NG `de`,
   45 phones) and trained the model from random weights on 22.2 hours of recorded German speech:
   [Thorsten-Voice](https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full) TV-2022.10-Neutral and the
   [HUI-Audio-Corpus-German](https://github.com/iisys-hof/HUI-Audio-Corpus-German) speaker Hokuspokus, both CC0.
   After 81,333 steps every word was clear, but the model sounded exactly like its data: read aloud.
2. **Two designed voices.** With [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 1.7B VoiceDesign I described
   voices by their qualities only (age range, timbre, manner of speaking) and kept one take per voice out of many
   as a reference clip ([`voice-design/references/`](voice-design/references)). Neither voice belongs to a
   real person.
3. **Conversational data.** 4,491 sentences ([`voice-design/build_texts.py`](voice-design/build_texts.py)):
   1,692 conversational lines written for this project (questions back, short answers, apologies, times, amounts,
   now and then a laugh, all in the informal "du" form) and 2,799 sentences from the Thorsten-Voice and HUI texts
   for a broad mix of German words. Qwen3-TTS 1.7B Base spoke each one in both voices, and Whisper checked every
   clip. 7.9 hours of it went into training.
4. **Fine-tune.** 23,000 more steps on that set, with `DE-F` and `DE-M` taking over the two speaker slots.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/training-dark.svg">
  <img alt="Training: 81,333 steps on 22.2 hours of recorded speech, then 23,000 steps on 7.9 hours of conversational speech" src="docs/img/training-light.svg" width="864">
</picture>

Sources, licences and every processing step are in [docs/data-de.md](docs/data-de.md).

## Use it

### Command line

```bash
tiny-voca-speak --checkpoint weights/tiny-voca-de.pt --voice DE-M --text-file brief.txt --output brief.wav
```

| Option | Default | Meaning |
|---|---|---|
| `--text` / `--text-file` | | The text, or a UTF-8 file with it |
| `--voice` | the first voice | `DE-F` or `DE-M`, or the names of a model you trained |
| `--speed` | 1.0 | Speaking rate |
| `--pitch-shift` | 0 | Added to log F0 (0.058 is about one semitone) |
| `--pitch-range` | 1.0 | Scales the pitch movement |

### Python

```python
from tiny_voca.infer import load_model, speak_text

model = load_model("weights/tiny-voca-de.pt")
audio, spoken = speak_text(model, "Moment, ich schau kurz nach.", "DE-M")   # 24 kHz float tensor
```

### Streaming & mid-sentence barge-in for voice agents

In a live voice agent, text arrives clause by clause from an LLM and the user can interrupt mid-sentence (barge-in via Silero VAD). `tiny_voca.infer.speak_stream` yields `20 ms` PCM frames (`~17 ms` time-to-first-audio on CPU) and cancels cleanly mid-utterance with a click-free `10 ms` raised-cosine fade-out:

```python
import threading
from tiny_voca.infer import load_model, speak_stream

model = load_model("weights/tiny-voca-de.pt")
cancel = threading.Event()  # set by your VAD thread when the user starts speaking

for chunk in speak_stream(model, llm_clauses, "DE-F", chunk_ms=20, fade_out_ms=10, cancel=cancel):
    play(chunk.audio)
    if chunk.interrupted:
        break
```

See [`examples/barge_in_demo.py`](examples/barge_in_demo.py) for a runnable demo. Clause-level token streaming on stdin/stdout is also available via `tiny_voca.stream`:

```bash
some-llm | python -m tiny_voca.stream --checkpoint weights/tiny-voca-de.pt | aplay -q -f S16_LE -r 24000 -c 1
```

`--whole-sentences` keeps the first clause in its sentence, `--vocos` adds the post-filter below.

### Home Assistant (Wyoming)

`tiny-voca-wyoming` serves the ONNX model over the [Wyoming protocol](https://github.com/OHF-Voice/wyoming), so
Home Assistant's Wyoming integration can use tiny-voca-de as a local voice. It runs on ONNX Runtime and does not use
PyTorch at run time.

```bash
pip install -e '.[wyoming]'
tiny-voca-wyoming --model weights/tiny-voca-de.onnx --uri tcp://0.0.0.0:10200
```

In Home Assistant: Settings, Devices & services, Add integration, Wyoming Protocol, then the address of the machine
and port 10200. Both voices, `DE-F` and `DE-M`, appear as voices of the text-to-speech entity. When the assistant's
language model streams its answer, the server speaks the first clause and then every sentence as soon as it is
complete, as `speak_stream` does. `--voice` sets the default voice, `--speed` the rate, `--whole-sentences` keeps
the first clause in its sentence. The AI-generated mark is part of the ONNX graph, so every answer carries it.

The package still depends on PyTorch for training. On a small device, install only what the server needs:
`pip install --no-deps -e . && pip install wyoming onnxruntime numpy espeakng-loader`.

### ONNX

The release also has `tiny-voca-de.onnx` and `tiny-voca-de.json`; `pip install -e '.[onnx]'` adds ONNX Runtime.

```python
import json
import numpy as np
import onnxruntime as ort
import soundfile as sf
from tiny_voca.text import phonemize

meta = json.load(open("weights/tiny-voca-de.json"))
session = ort.InferenceSession("weights/tiny-voca-de.onnx", providers=["CPUExecutionProvider"])
phones = phonemize("Moment, ich schau kurz nach.")
one = lambda value: np.array([value], np.float32)
audio = session.run(["audio"], {
    "tokens": np.array([phones.ids], np.int64), "stress": np.array([phones.stress], np.int64),
    "voice": np.array([meta["voices"].index("DE-F")], np.int64),
    "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)})[0][0]
sf.write("moment.wav", audio, meta["sample_rate"])
```

One call reads one sentence of up to 512 phonemes (`max_tokens`), so split longer text first, as `speak_text`
does. To export the checkpoint yourself, run `python -m tiny_voca.export --checkpoint weights/tiny-voca-de.pt
--output tiny-voca-de.onnx`. Adding `--int8 acoustic` stores the acoustic layers with 8-bit weights. The file
gets smaller and about 20 % faster, but the timbre changes slightly, so listen before you use it.

### Vocos post-filter (experimental)

On phone speakers the voice can sound metallic: the built-in vocoder makes overtones between 2 and 5 kHz that are
more regular than a real voice's, and small speakers bring that range forward. A
[Vocos](https://github.com/gemelo-ai/vocos) network, trained on the model's own output next to the recordings,
resynthesises the audio and removes most of that edge. Two of them are in release v0.1.2:

| File | Size | Text to audio | Word errors (`DE-F` / `DE-M`) |
|---|---|---|---|
| without post-filter | | 209-222x | 5.4 % / 6.8 % |
| `tiny-voca-de-vocos-small.pt` | 8 MB | 156-160x | 6.2 % / 7.4 % |
| `tiny-voca-de-vocos-big.pt` | 54 MB | 88-92x | 4.5 % / 5.4 % |

```bash
tiny-voca-speak --checkpoint weights/tiny-voca-de.pt --vocos weights/tiny-voca-de-vocos-small.pt \
  --text "Moment, ich schau kurz nach." --output moment.wav
```

In Python, pass `vocos=load_vocos(path)` (from `tiny_voca.vocos`) to `speak_text`. Measured on the 30 held-out
sentences with PyTorch on 4 CPU threads (`scripts/compare_de.py score`, Whisper small) while the GPU was training,
so the speeds are a lower bound and not comparable with the ONNX numbers above. It is experimental: on good
speakers some listeners hear the plain model as clearer, the small one has slightly more word errors, and there is
no ONNX export of it yet. The post-filter adds the AI-generated mark itself (see below).

### Android and sherpa-onnx

The release also has the model in the Piper format of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 1.x:
`tiny-voca-de-sherpa.onnx` and `tiny-voca-de-sherpa-tokens.txt`. With
[SherpaTTS](https://github.com/woheller69/ttsEngine) it becomes a system voice on Android, for e-book readers such
as Librera too:

1. Download both files to the phone.
2. In SherpaTTS, open the language list and tap "Install Piper Model from SD". Enter `deu` as the language code,
   pick `tiny-voca-de-sherpa.onnx` as the model and `tiny-voca-de-sherpa-tokens.txt` as the tokens file. The app
   keeps one voice per language, so remove another German voice first.
3. Speaker 0 is `DE-F`, speaker 1 is `DE-M`.

sherpa-onnx reads the text with its own eSpeak NG, so the German normalizer does not run (dates, abbreviations and
units come out as eSpeak reads them). A small graph in front of the unchanged release model turns sherpa's IPA
codepoints into the model's phonemes, and the AI-generated mark stays in the audio. On the 4,491 sentences of
`voice-design/scripts.jsonl` the phonemes match `tiny_voca.text.phonemize` for 89 % of the texts and 99.7 % of the
phonemes; most of the rest is `t s` read as `ts` and `p f` as `pf` (`scripts/check_sherpa.py`). Through
sherpa-onnx 1.13, the version in SherpaTTS 3.4, the 30 held-out sentences have 4.5 % (`DE-F`) and 5.4 % (`DE-M`)
word errors (Whisper small, `scripts/compare_de.py`) at 216x real time on 4 threads. sherpa-onnx 2.x no longer
contains eSpeak NG and cannot read text with this model by itself.

To build the two files yourself: `TINY_VOCA_FRONTEND=de PYTHONPATH=src python scripts/export_sherpa.py
weights/tiny-voca-de.onnx sherpa/`.

### Phonemes

The model reads eSpeak NG phonemes. By default they come from the eSpeak NG library in the
[`espeakng-loader`](https://pypi.org/project/espeakng-loader/) package, which runs inside the Python process at
about 0.05 ms per phrase.

The model itself was trained on the eSpeak NG WebAssembly build from npm, and `TINY_VOCA_ESPEAK=wasm` selects it
(it needs Node.js 20+ and `npm install`). On the training text both give the same phonemes for 98.6 % of the
phrases; the rest are small stress and dictionary differences of the newer library. With the WebAssembly build
the word errors are 5.1 % (`DE-F`) and 6.0 % (`DE-M`), but text to audio drops to about 55x, because each
phrase takes about 20 ms.

Licence note: eSpeak NG is GPL-3.0. By default its library is loaded into the Python process from
`espeakng-loader`, a dependency of this package. If eSpeak NG has to stay a separate program for you, use
`TINY_VOCA_ESPEAK=wasm`. Then it runs in Node.js, and only text goes in and phonemes come out.

## Train your own voice

Your own recordings, or a voice you design from a description: [docs/train-your-voice.md](docs/train-your-voice.md)
walks through it step by step. It fine-tunes the released model, so the new voice starts with everything the
release already knows about German. The short version:

```bash
pip install -e '.[prepare,annotate,onnx]' && npm install
export TINY_VOCA_ESPEAK=wasm
gh release download v0.1.1 --dir weights --pattern 'tiny-voca-de-train.pt'
# voices/anna-config.json: configs/de/train.json with "speakers": ["ANNA"]
# recordings/anna: metadata.csv (name|text) and wavs/<name>.wav
python tools/prepare_de.py --config voices/anna-config.json --output data/anna-features --folder ANNA=recordings/anna
python -m tiny_voca.annotate --config voices/anna-config.json --features data/anna-features \
  --output data/anna-annotations --dataset-revision anna-1
python -m tiny_voca.train --config voices/anna-config.json --train data/anna-annotations/train.jsonl \
  --validation data/anna-annotations/validation.jsonl --output runs/anna \
  --init-from weights/tiny-voca-de-train.pt --new-data --voice-init ANNA=DE-F --steps 127333 --max-seconds 86400
tiny-voca-speak --checkpoint runs/anna/inference.pt --voice ANNA --text "Hallo, ich bin Anna." --output anna.wav
```

The fine-tune of the release took about 9 hours on a Radeon RX 6800. Working on this repository with a coding
agent? [AGENTS.md](AGENTS.md) has the map, the commands and the rules that are easy to break.

### Reproduce the release

```bash
pip install -e '.[prepare,annotate]'
npm install                                   # the eSpeak NG build the model was trained on
export TINY_VOCA_FRONTEND=de TINY_VOCA_ESPEAK=wasm
python tools/prepare_de.py --config configs/de/train.json --output features \
  --thorsten <TV-2022.10-Neutral parquet dir> --hui <Hokuspokus_Clean.zip>      # stage 1
# stage 2: --synth data/synth instead of --thorsten/--hui
python -m tiny_voca.annotate --config configs/de/train.json --features features --output annotations --dataset-revision de
python -m tiny_voca.train --config configs/de/train.json \
  --train annotations/train.jsonl --validation annotations/validation.jsonl --output runs/de
# stage 2, on the new annotations:  --init-from runs/de/last.pt --new-data --steps 104333
```

The sentences are in [`voice-design/scripts.jsonl`](voice-design/scripts.jsonl). The recordings need
Qwen3-TTS (`pip install -e '.[voice]'`) and a GPU: `python voice-design/generate.py --root data/synth`. If it stops,
run it again; it continues where it left off and exits with code 10 when all clips are done.

## Tests

```bash
TINY_VOCA_FRONTEND=espeak PYTHONPATH=src:tests python -m unittest discover -s tests
```

`tests/test_german.py` covers the German text rules and both eSpeak NG back ends. The other tests come from
tiny-voca and cover the model, training and export.

## Marked as AI-generated

Every audio tiny-voca-de makes carries an inaudible, machine-readable mark, as far as technically feasible under
Article 50(2) of the EU AI Act. The vocoder adds a fixed pattern at 2 to 8 kHz, shaped by the speech's own spectrum
and 22 dB below it, so it is quiet where the voice is quiet and absent in pauses. It costs no measurable speed. The
command line tool also writes "AI-generated speech" into the file's metadata.

Check a file:

```bash
tiny-voca-check speech.wav        # or: python -m tiny_voca.check speech.wav
```

Measured with `scripts/check_watermark.py`: all 74 clips of 0.5 to 7 seconds found, 73 of 74 after MP3 at
64 kbit/s, and no false alarm in 1,440 clips without the mark (Thorsten-Voice, HUI, Qwen3-TTS, Piper, apptor and
the unmarked first release). The pattern is public. The mark makes the origin checkable; it is not built to resist
deliberate removal. Please do not use the voices to pass as a real person.

The Vocos post-filter rebuilds the audio from its mel spectrogram, which removes the model's mark, so its head adds
the same pattern again to the spectrum it predicts, 22 dB below that spectrum's envelope, before the inverse STFT
([`src/tiny_voca/vocos.py`](src/tiny_voca/vocos.py)). On the 30 held-out sentences in both voices it was found in
60 of 60 clips with either post-filter, 60 of 60 after MP3 at 64 kbit/s, and in none of the 60 clips of the same
post-filter without it.

## Limits

- German only. English words get a German pronunciation.
- Two voices ship. A new voice needs recordings and a fine-tune (see
  [Train your own voice](#train-your-own-voice)); there is no instant cloning from a short clip and no emotion control.
- The small built-in waveform generator can add a light buzz to some sentences.
- No streaming yet.

## Other German tiny-voca models

- [apptor-tiny-tts](https://huggingface.co/apptor/apptor-tiny-tts) is trained on synthetic speech of read
  Common Voice sentences and comes with a Vocos filter and its own letter-to-sound model, so it also runs in the
  browser. There is an [Austrian version](https://huggingface.co/apptor/apptor-tiny-tts-at) too. It is in the
  comparison above.
- [Fraunhofer-IEM/tiny-voca-de-en](https://huggingface.co/Fraunhofer-IEM/tiny-voca-de-en) speaks German and
  English with 4 or 32 designed voices per language. It is not in the comparison because it needs its own text
  pipeline.

## Support

tiny-voca-de is free and stays free. If it is useful to you, you can support my work on it through
[GitHub Sponsors](https://github.com/sponsors/marselnenaj). It pays for the electricity of the training nights and
for time on the next version. A star on the repository helps others find it too.

tiny-voca-de builds on n4ze3m's [tiny-voca](https://github.com/n4ze3m/tiny-voca), which you can support on
[Ko-fi](https://ko-fi.com/n4ze3m).

## Licence and credits

Code and weights are Apache-2.0, like tiny-voca ([LICENSE](LICENSE), [NOTICE](NOTICE)). Every tiny-voca file
that I changed says so in its first line. The original README of tiny-voca is in
[docs/tiny-voca-README.md](docs/tiny-voca-README.md); the model card, dataset card and the other documents under
`docs/` without `-de` in their name describe the English model.

- [tiny-voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m (Apache-2.0): architecture, training code and recipe.
- Thorsten-Voice by Thorsten Müller and HUI-Audio-Corpus-German (both CC0): recorded speech for stage 1.
- Qwen3-TTS 1.7B VoiceDesign and Base (Apache-2.0): voice design and the conversational recordings.
- eSpeak NG (GPL-3.0): phonemes. It is loaded at run time from `espeakng-loader` or run through Node.js and is
  not part of this repository or the weights (see the licence note under [Phonemes](#phonemes)).
- wav2vec2 `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0): alignment of the training audio.
- Whisper small through faster-whisper (MIT): screening and evaluation.
- Vocos by Hubert Siuzdak / gemelo-ai (MIT): the post-filter's architecture, re-implemented in
  `src/tiny_voca/vocos.py`. The big post-filter is fine-tuned from `charactr/vocos-mel-24khz` (MIT).
