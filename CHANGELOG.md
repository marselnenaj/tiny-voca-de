# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
