# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-18

### Added
- Clean from-scratch 19.7 MB German model (`DE-F`, `DE-M`, 4.5M parameters, zero Vocos) trained on 24,000 pure studio clips with continuous float32 Praat F0/voicing — eliminating metallic coloration while running at `260×` real-time on 4 CPU threads (`119×` on 1 core).
- 10 conversational delivery styles (`warm`, `happy`, `excited`, `amused`, `empathetic`, `sad`, `surprised`, `thinking`, `serious`, `annoyed`, plus `neutral`) and 3 curated human vocalizations (`<laugh>` / `[lacht]`, `<relief>` / `[puh]`, `<uhm>` / `[ähm]`) at zero extra compute cost.
- Low-latency `20 ms` frame streaming with click-free `10 ms` raised-cosine fade-out mid-sentence barge-in (`tiny_voca.infer.speak_stream(..., cancel=event)` and `examples/barge_in_demo.py`).
- German Denglisch & tech initialism pronunciation rules (*Update, Meeting, Feedback, Design, Megabyte, offline, clever, CPU, GPU, API, TTS, KI, ONNX, LLM, URL, SSD*...).
- Home Assistant Wyoming server (`tiny-voca-wyoming`) and Sherpa-ONNX export (`tiny-voca-de-sherpa.onnx`).

## [0.1.3]

### Security
- Hardened `.github/workflows/dependabot-automerge.yml` (`pull_request_target`, `github.actor == 'dependabot[bot]'`, allowlisted semver patch/minor updates, SHA-pinned actions, `timeout-minutes: 5`).
- Pinned all GitHub Actions workflows to commit SHAs, added job timeouts, and pinned the `dizione` git dependency to an immutable commit SHA.
- Added `SECURITY.md`, `uv.lock`, and `ruff` linting in CI.

### Fixed
- Added read timeouts, bounded stderr capture, and `atexit` process cleanup for Node phonemizer workers in `src/tiny_voca/text_de.py`.
- Closed `ZipFile` handles via context managers and bounded LRU cache cleanup in `tools/prepare_de.py`.
- Added explicit timeouts to external `ffmpeg` subprocess calls.

## [0.1.2]

- Initial public release of German conversational TTS voices on tiny-voca.
