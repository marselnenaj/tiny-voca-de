"""A machine-readable mark in the speech tiny-voca-de produces (EU AI Act, Article 50(2), as far as technically
feasible).

The mark is a fixed pseudo-random pattern, band-limited to 2-8 kHz and repeated every ``BLOCK`` samples. It is
added inside the vocoder, in the short-time spectrum of the noise branch, and scaled per frame and frequency by the
spectral envelope of the speech being made (both filter responses together), ``LEVEL_DB`` below it. It therefore
has the speech's own spectral shape and timing: quieter where the voice is quiet, silent in pauses, no lead
before onsets. It costs one multiply-add per noise-branch bin.

The pattern is public on purpose, so anyone can check a file: ``python -m tiny_voca.check file.wav``. The check
flattens the speech spectrum (every short-time spectrum bin to unit magnitude, PHAT), keeps 2-8 kHz, folds windows of the
result onto the pattern length (every block weighted alike, a partial last block by its share) and correlates with
the pattern at every circular offset. Windows of about 1.4 s and 0.7 s are scored; the result is the larger median.
Utterances under two seconds carry the mark up to ``BOOST_DB`` louder (``mark_gain``), so that a short reply such as
"Ja." is found even with its leading silence cut. It survives gain changes, a
cut start, joined utterances, 16-bit WAV, resampling and MP3 at 64 kbit/s (see ``scripts/check_watermark.py`` for
the measured rates; clips under a second survive MP3 less reliably). Audio of v0.2 and later needs this version
of the check: an older one scores clips under 0.34 s as 0. It is not meant to resist deliberate removal.
"""
import math

import numpy as np
import torch

SAMPLE_RATE = 24000
BLOCK = 4096
SEED = 20261201
BAND = (2000.0, 8000.0)
LEVEL_DB = -22.0          # mark below the speech envelope, per frequency bin
BOOST_DB = 5.0            # louder in short utterances, which give the check few samples (no difference heard):
BOOST_SECONDS = (1.0, 2.0)  # full boost up to the first length, none from the second, linear between
THRESHOLD = 6.0           # detection score that counts as marked
WINDOW_BLOCKS = (8, 4)    # detection windows: about 1.4 s and 0.7 s, half overlapping
MIN_BLOCKS = 1.5          # shortest window scored (about 0.26 s)


def _pattern():
    noise = np.random.default_rng(SEED).standard_normal(BLOCK)
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(BLOCK, 1 / SAMPLE_RATE)
    spectrum[(freqs < BAND[0]) | (freqs > BAND[1])] = 0
    pattern = np.fft.irfft(spectrum, BLOCK)
    return pattern / np.sqrt(np.mean(pattern ** 2))


PATTERN = _pattern()


def pattern_spectrum(fft, hop, window):
    """STFT of the repeating pattern on a frame grid centred at multiples of ``hop`` (as ``torch.stft`` with
    ``center=True``): complex [BLOCK // hop, fft // 2 + 1], row j for every frame j + k * (BLOCK // hop).

    Scaled so that a bin carries the power a white source of unit variance would have there; the pattern puts its
    unit power into half of the band, hence the 1 / sqrt(2)."""
    if BLOCK % hop:
        raise ValueError("the hop must divide the pattern length")
    tiled = np.tile(PATTERN, 3)
    starts = BLOCK + np.arange(BLOCK // hop) * hop - fft // 2
    frames = np.stack([tiled[s:s + fft] for s in starts]) * window.double().cpu().numpy()
    return torch.from_numpy(np.fft.rfft(frames, axis=1) / math.sqrt(2)).to(torch.complex64)


def mark_gain(samples):
    """Amplitude of the mark relative to the speech envelope for an utterance of ``samples`` (a number or a tensor,
    one per row): ``LEVEL_DB``, raised by up to ``BOOST_DB`` for short utterances."""
    seconds = torch.as_tensor(samples, dtype=torch.float32) / SAMPLE_RATE
    full, none = BOOST_SECONDS
    boost = torch.clamp((none - seconds) / (none - full), 0.0, 1.0) * BOOST_DB
    return torch.pow(10.0, (LEVEL_DB + boost) / 20)


def mark_spectrum(noise_response, harmonic_response, table, samples=None):
    """Spectrum to add to the noise branch after filtering: [B, frames, bins] complex.

    noise_response [B, frames, bins] (256-point frames every 64 samples), harmonic_response [B, sub-frames, 2 bins - 1]
    (512-point frames every 128 samples): noise frame j and bin k sit at harmonic frame j // 2 and bin 2 k.
    ``samples`` [B]: every row's own length for ``mark_gain`` (default: the padded length)."""
    frames = noise_response.shape[1]
    steps = torch.arange(frames, device=noise_response.device)
    harmonic = harmonic_response[:, torch.div(steps, 2, rounding_mode="floor")][..., ::2]
    envelope = torch.sqrt(noise_response.abs() ** 2 + harmonic.abs() ** 2)
    rows = table.to(noise_response.device).index_select(0, steps % table.shape[0])
    if samples is None:
        samples = torch.full((noise_response.shape[0],), frames * 64.0)          # noise frames are 64 samples apart
    gain = mark_gain(samples).to(envelope.device).reshape(-1, 1, 1)
    return gain * envelope * rows[None]


def _whiten(x, fft=1024, hop=256):
    """Phase transform (PHAT): every short-time spectrum bin scaled to unit magnitude and resynthesized, so loud
    harmonics no longer drown the mark, which sits a fixed distance below the speech in every bin."""
    window = np.hanning(fft + 1)[:-1]
    padded = np.pad(x, (fft // 2, fft // 2 + fft))
    frames = np.lib.stride_tricks.sliding_window_view(padded, fft)[::hop]
    spectrum = np.fft.rfft(frames * window, axis=1)
    magnitude = np.abs(spectrum)
    spectrum = spectrum / (magnitude + 1e-6 * magnitude.max() + 1e-12)
    pieces = np.fft.irfft(spectrum, fft, axis=1) * window
    out = np.zeros(len(padded))
    norm = np.zeros(len(padded))
    for k in range(fft // hop):          # overlap-add in strided slabs
        part = pieces[:, k * hop:(k + 1) * hop].reshape(-1)
        out[k * hop:k * hop + len(part)] += part
        norm[k * hop:k * hop + len(part)] += np.tile(window[k * hop:(k + 1) * hop] ** 2, len(pieces))
    return (out / np.maximum(norm, 1e-9))[fft // 2:fft // 2 + len(x)]


def _band(x):
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    spectrum[(freqs < BAND[0]) | (freqs > BAND[1])] = 0
    return np.fft.irfft(spectrum, len(x))


_REFERENCE = np.conj(np.fft.rfft(PATTERN))


def _window_scores(x, blocks_per_window):
    """Scores of the windows of ``x``. A window may end in a partial block (at least half a block): it is padded with
    zeros and weighted by the share of the block it fills, so short clips use all their samples."""
    size = BLOCK * blocks_per_window
    loud = np.sqrt(np.mean(x ** 2)) if len(x) else 0.0
    out = []
    for start in range(0, max(len(x) - size + 1, 1), size // 2):
        window = x[start:start + size]
        if len(window) < MIN_BLOCKS * BLOCK or np.sqrt(np.mean(window ** 2)) < 0.1 * loud:
            continue
        blocks = -(-len(window) // BLOCK)
        folded = np.zeros(blocks * BLOCK)
        folded[:len(window)] = window
        folded = folded.reshape(blocks, BLOCK)
        share = np.ones((blocks, 1))
        share[-1] = (len(window) - (blocks - 1) * BLOCK) / BLOCK
        folded = folded / (np.sqrt(np.mean(folded ** 2, axis=1, keepdims=True) / share) + 1e-12)
        corr = np.fft.irfft(np.fft.rfft(folded.sum(0)) * _REFERENCE, BLOCK)
        out.append(float(corr.max() / (corr.std() + 1e-12)))
    return out


def score(audio, sample_rate=SAMPLE_RATE):
    x = np.asarray(audio, np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = math.gcd(int(sample_rate), SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, int(sample_rate) // g)
    x = _band(_whiten(x))
    medians = [float(np.median(s)) for s in (_window_scores(x, b) for b in WINDOW_BLOCKS) if s]
    return max(medians) if medians else 0.0


def detect(audio, sample_rate=SAMPLE_RATE):
    """(marked, score)."""
    value = score(audio, sample_rate)
    return value >= THRESHOLD, value
