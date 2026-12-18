"""The AI-generated mark: added by the vocoder only when asked, found after ordinary handling, absent otherwise."""
import unittest

import numpy as np
import torch

from tiny_voca import watermark
from tiny_voca.watermark import SAMPLE_RATE, THRESHOLD, detect
from test_export import small_model, utterance


def speak(model, mark, length=70, voice=0):
    tokens, stress = utterance(length)
    audio, lengths, _ = model.synthesize(tokens, stress, torch.tensor([length]), torch.tensor([voice]), mark=mark)
    return audio[0, :int(lengths[0])].numpy()


class WatermarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = small_model()
        cls.plain, cls.marked = speak(cls.model, False), speak(cls.model, True)

    def test_pattern_spectrum_resynthesizes_the_pattern(self):
        window = torch.hann_window(256)
        table = watermark.pattern_spectrum(256, 64, window) * np.sqrt(2)
        frames = torch.cat([table] * 3).T[None]            # three pattern lengths of frames
        audio = torch.istft(frames, 256, 64, window=window, center=True)[0].numpy()
        middle = audio[watermark.BLOCK:2 * watermark.BLOCK]
        self.assertLess(np.abs(middle - watermark.PATTERN).max(), 1e-4)

    def test_mark_is_quiet_and_only_on_request(self):
        difference = self.marked - self.plain
        self.assertGreater(10 * np.log10((self.plain ** 2).sum() / (difference ** 2).sum()), 20)
        self.assertTrue(np.array_equal(speak(self.model, False), self.plain))

    def test_found_after_ordinary_handling(self):
        handled = {
            "as is": (self.marked, SAMPLE_RATE),
            "quieter": (0.2 * self.marked, SAMPLE_RATE),
            "start cut": (self.marked[1234:], SAMPLE_RATE),
            "16-bit": (np.round(self.marked * 32767 / np.abs(self.marked).max()) / 32767, SAMPLE_RATE),
            "joined": (np.concatenate([self.marked, speak(self.model, True, length=40, voice=1)]), SAMPLE_RATE),
        }
        from scipy.signal import resample_poly
        handled["48 kHz"] = (resample_poly(self.marked, 2, 1), 48000)
        for name, (audio, rate) in handled.items():
            found, score = detect(audio, rate)
            self.assertTrue(found, f"{name}: score {score:.1f}")

    def test_not_found_without_the_mark(self):
        found, score = detect(self.plain)
        self.assertFalse(found, f"score {score:.1f}")
        self.assertLess(score, THRESHOLD - 1)
        self.assertFalse(detect(np.random.default_rng(0).standard_normal(4 * SAMPLE_RATE))[0])


    def test_short_utterances_carry_a_louder_mark(self):
        db = lambda seconds: 20 * float(torch.log10(watermark.mark_gain(seconds * SAMPLE_RATE)))
        self.assertAlmostEqual(db(0.4), watermark.LEVEL_DB + watermark.BOOST_DB, places=4)
        self.assertAlmostEqual(db(1.5), watermark.LEVEL_DB + watermark.BOOST_DB / 2, places=4)
        self.assertAlmostEqual(db(5.0), watermark.LEVEL_DB, places=4)
        gains = watermark.mark_gain(torch.tensor([0.4, 5.0]) * SAMPLE_RATE)       # one per row of a batch
        self.assertGreater(float(gains[0]), float(gains[1]))

    def test_a_clip_shorter_than_two_blocks_is_scored(self):
        clip = self.marked[:int(1.6 * watermark.BLOCK)]
        self.assertGreater(watermark.score(clip), 0.0)
        self.assertEqual(watermark.score(clip[:int(1.4 * watermark.BLOCK)]), 0.0)          # under MIN_BLOCKS
        self.assertFalse(detect(np.random.default_rng(1).standard_normal(int(1.6 * watermark.BLOCK)))[0])


if __name__ == "__main__":
    unittest.main()
