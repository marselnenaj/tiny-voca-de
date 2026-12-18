"""Tests for low-latency streaming and mid-sentence barge-in interruption (speak_stream)."""
import threading
import unittest
from unittest.mock import patch
import torch

from tiny_voca.config import Config
from tiny_voca.infer import StreamChunk, _apply_cosine_fade_out, speak_stream
from tiny_voca.model import TinyVoca
from tiny_voca.text import BOS, EOS, PHONE_SET, SYMBOLS, SYMBOL_TO_ID, Phonemized


def _fake_phonemize(text):
    # Deterministic valid phoneme sequence using guaranteed phone tokens (works under any frontend without espeak-ng).
    phones = sorted(PHONE_SET)
    toks = [BOS] + [phones[i % len(phones)] for i in range(12)] + [EOS]
    ids = tuple(SYMBOL_TO_ID[s] for s in toks)
    stress = tuple(1 if i == 2 else 0 for i in range(len(toks)))
    return Phonemized(tuple(toks), ids, stress, ())


class StreamingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        cfg = Config(speakers=("DE-F", "DE-M"), styles=("neutral", "happy"), vocab_size=len(SYMBOLS),
                     channels=32, heads=2, feedforward=64, encoder_layers=1, prosody_layers=1, acoustic_layers=1,
                     predictor_channels=32)
        self.model = TinyVoca(cfg).eval()

    def test_cosine_fade_out_ends_cleanly_at_zero(self):
        frame = torch.ones(480, dtype=torch.float32)
        faded = _apply_cosine_fade_out(frame, 240)
        self.assertEqual(faded.shape, (240,))
        self.assertEqual(float(faded[0]), 1.0)
        self.assertLess(abs(float(faded[-1])), 1e-6)
        self.assertTrue(bool(torch.all(faded[:-1] >= faded[1:])))

    def test_speak_stream_emits_20ms_frames_and_finishes(self):
        with patch("tiny_voca.infer.phonemize", side_effect=_fake_phonemize):
            chunks = list(speak_stream(self.model, "Hallo Welt. Wie geht es dir?", "DE-F", chunk_ms=20))
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(isinstance(c, StreamChunk) for c in chunks))
        self.assertTrue(chunks[-1].final)
        self.assertFalse(chunks[-1].interrupted)
        self.assertEqual(max(c.audio.numel() for c in chunks[:-1]), 480)
        self.assertGreater(sum(c.audio.numel() for c in chunks), 480)

    def test_speak_stream_barge_in_cancels_mid_sentence_and_skips_rest(self):
        cancel = threading.Event()
        emitted = []
        txt = "Erster Satz mit ein paar Wörtern. Zweiter Satz darf nie gesprochen werden."
        with patch("tiny_voca.infer.phonemize", side_effect=_fake_phonemize):
            for i, chunk in enumerate(speak_stream(self.model, txt, "DE-F", chunk_ms=20, fade_out_ms=10, cancel=cancel)):
                emitted.append(chunk)
                if i == 2:
                    cancel.set()
        self.assertEqual(len(emitted), 4)
        last = emitted[-1]
        self.assertTrue(last.interrupted)
        self.assertTrue(last.final)
        self.assertLessEqual(last.audio.numel(), 240)
        self.assertLess(abs(float(last.audio[-1])), 1e-5)
        self.assertTrue(all("Zweiter Satz" not in c.text for c in emitted))

    def test_speak_stream_accepts_iterable_llm_clauses(self):
        clauses = iter(["[happy] Super, das klappt!", "Und das ist der zweite Satz."])
        with patch("tiny_voca.infer.phonemize", side_effect=_fake_phonemize):
            chunks = list(speak_stream(self.model, clauses, "DE-F", chunk_ms=20))
        styles_seen = {c.style for c in chunks if c.audio.numel() > 0}
        self.assertIn("happy", styles_seen)
        self.assertTrue(chunks[-1].final and not chunks[-1].interrupted)


if __name__ == "__main__":
    unittest.main()
