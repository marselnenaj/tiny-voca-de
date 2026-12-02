"""The Vocos post-filter: release file round trip, output length, and the AI-generated mark in its output."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from tiny_voca import watermark
from tiny_voca.vocos import Vocos, load_vocos, save_vocos


def filterbank(bins=513, mels=100):
    """Triangular mel-like filters (the real one comes with the release file)."""
    edges = np.linspace(0, bins - 1, mels + 2)
    k = np.arange(bins)[:, None]
    up = (k - edges[None, :-2]) / (edges[1:-1] - edges[:-2])[None]
    down = (edges[None, 2:] - k) / (edges[2:] - edges[1:-1])[None]
    return torch.from_numpy(np.clip(np.minimum(up, down), 0, None)).float()


def speechlike(seconds=3.0, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    f0 = 180 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / rate
    voiced = sum(np.sin(h * phase) / h for h in range(1, 40))
    noise = np.random.default_rng(1).standard_normal(len(t)) * 0.05
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t) ** 2
    return torch.from_numpy((0.1 * envelope * voiced + noise).astype(np.float32))[None]


class VocosTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Vocos(filterbank(), dim=32, layers=2).eval()
        with torch.no_grad():                        # a plausible spectrum: magnitudes near the input's, random phase
            self.model.head.out.bias.zero_()

    def test_release_file_round_trip(self):
        state = {f"backbone.{k}": v for k, v in self.model.backbone.state_dict().items()}
        state |= {f"head.out.{k}": v for k, v in self.model.head.out.state_dict().items()}
        state["feature_extractor.mel_spec.mel_scale.fb"] = torch.zeros(1)          # dropped on export
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "v.pt"
            save_vocos(state, filterbank(), "32x2", path, step=1)
            loaded = load_vocos(path)
        x = speechlike(1.0)
        with torch.inference_mode():
            torch.testing.assert_close(loaded(x), self.model(x))
            self.assertEqual(loaded(x).shape, x.shape)
        with tempfile.TemporaryDirectory() as folder:
            torch.save({"format": "other"}, Path(folder) / "bad.pt")
            with self.assertRaisesRegex(ValueError, "not a tiny-voca-de Vocos file"):
                load_vocos(Path(folder) / "bad.pt")

    def test_output_carries_the_mark(self):
        x = speechlike()
        with torch.inference_mode():
            marked = self.model(x)[0].numpy()
            spectrum = self.model.head(self.model.backbone(self.model.log_mel(x)))
            plain = torch.istft(spectrum, 1024, 256, 1024, self.model.window, center=True)[0].numpy()
        self.assertTrue(watermark.detect(marked)[0])
        self.assertFalse(watermark.detect(plain)[0])
        # Below the audio. This untrained network's random phases partly cancel in the overlap-add while the mark does
        # not, so only a loose bound here; the trained post-filters measure about -33 dB.
        n = min(len(marked), len(plain))
        level = 10 * np.log10(np.mean((marked[:n] - plain[:n]) ** 2) / np.mean(plain[:n] ** 2))
        self.assertLess(level, -12)


if __name__ == "__main__":
    unittest.main()
