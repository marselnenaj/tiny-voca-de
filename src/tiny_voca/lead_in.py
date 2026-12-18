"""The silence before the first sound of an answer.

Every utterance starts with about 150 ms of silence: the model gives the start token the pause the recordings had
before their first word. Between sentences that silence is the pause a speaker makes; at the start of an answer it
is mostly waiting time, longer than the model takes to compute the utterance. ``speak_stream`` and the Wyoming server
therefore cut it to ``KEEP_SECONDS`` on the first piece of an answer and leave the later pieces as they are. 100 ms
stay: with 20 or 60 ms an audio player that starts from silence swallowed the start of "Mach ich." in a listening
test.

The AI-generated mark stays detectable in a cut short reply: the check uses partial blocks, and short utterances
carry the mark louder (``watermark.mark_gain``). Plain NumPy, so the ONNX-only server can use it without torch.
"""
import numpy as np

KEEP_SECONDS = 0.10       # silence left before the first sound: with less, players starting from cold swallow the onset
FLOOR_DB = -45.0          # a 5 ms frame this far below the loudest one counts as silence
FRAME_SECONDS = 0.005


def lead_in(wave, rate=24000):
    """Samples that can be cut from the start of ``wave`` (1-D, NumPy or a CPU tensor): the silence before its first
    sound, less ``KEEP_SECONDS``. 0 for silent or very short audio."""
    x = np.asarray(wave, dtype=np.float32)
    frame = max(1, int(rate * FRAME_SECONDS))
    count = len(x) // frame
    if count == 0:
        return 0
    rms = np.sqrt(np.mean(x[:count * frame].reshape(count, frame).astype(np.float64) ** 2, axis=1))
    loudest = float(rms.max())
    if loudest <= 0:
        return 0
    first = int(np.argmax(rms > loudest * 10 ** (FLOOR_DB / 20)))
    return max(0, first * frame - int(rate * KEEP_SECONDS))


def trim_lead_in(wave, rate=24000):
    """``wave`` without the silence before its first sound (``KEEP_SECONDS`` of it are kept)."""
    return wave[lead_in(wave, rate):]
