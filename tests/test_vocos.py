"""The Vocos post-filter: release file round trip, output length, and the AI-generated mark in its output."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from tiny_voca import watermark
import argparse

from tiny_voca.vocos import (DirectVocos, FlowMelVocos, Vocos, add_vocos_arguments, find_vocos, load_vocos,
                              save_direct_vocos, save_flow_mel_vocos, save_vocos, vocos_from_arguments)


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

    def test_default_post_filter_next_to_the_checkpoint(self):
        parser = argparse.ArgumentParser()
        add_vocos_arguments(parser)
        state = {f"backbone.{k}": v for k, v in self.model.backbone.state_dict().items()}
        state |= {f"head.out.{k}": v for k, v in self.model.head.out.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            checkpoint = folder / "tiny-voca-de.pt"
            notes = []
            # none there: the plain vocoder, and the command says so
            self.assertIsNone(find_vocos(checkpoint))
            self.assertIsNone(vocos_from_arguments(parser.parse_args([]), checkpoint, say=notes.append))
            self.assertEqual(len(notes), 1)
            self.assertIn("--no-vocos", notes[0])
            # the small one alone is used; the big one wins over it; the plain name wins over both
            for name in ("tiny-voca-de-vocos-small.pt", "tiny-voca-de-vocos-big.pt", "tiny-voca-de-vocos.pt"):
                save_vocos(state, filterbank(), "32x2", folder / name)
                self.assertEqual(find_vocos(checkpoint), folder / name)
            self.assertIsInstance(vocos_from_arguments(parser.parse_args([]), checkpoint, say=notes.append), Vocos)
            # --no-vocos: none, without a note; --vocos: that file
            self.assertIsNone(vocos_from_arguments(parser.parse_args(["--no-vocos"]), checkpoint, say=notes.append))
            self.assertEqual(len(notes), 1)
            other = folder / "elsewhere.pt"
            save_vocos(state, filterbank(), "32x2", other)
            self.assertIsInstance(vocos_from_arguments(parser.parse_args(["--vocos", str(other)]), checkpoint), Vocos)
        with self.assertRaises(SystemExit):
            parser.parse_args(["--no-vocos", "--vocos", "x.pt"])

    def test_direct_vocos_round_trip_watermark_and_onnx(self):
        import onnxruntime as ort
        from tiny_voca.config import Config
        from tiny_voca.export import export
        from tiny_voca.model import TinyVoca
        from tiny_voca.text import SYMBOLS

        torch.manual_seed(1)
        c = Config(speakers=("DE-F", "DE-M"), vocab_size=len(SYMBOLS), channels=32, heads=2, feedforward=64,
                   encoder_layers=1, prosody_layers=1, acoustic_layers=1, predictor_channels=16)
        m = TinyVoca(c).eval()
        dv = DirectVocos(c.channels + 3, dim=32, layers=2).eval()
        with torch.no_grad():
            dv.head.out.bias.zero_()
        with tempfile.TemporaryDirectory() as folder:
            p_dv = Path(folder) / "dv.pt"
            p_onnx = Path(folder) / "dv.onnx"
            save_direct_vocos(dv.state_dict(), c.channels + 3, "32x2", p_dv, step=1)
            loaded = load_vocos(p_dv)
            self.assertIsInstance(loaded, DirectVocos)
            tokens = torch.tensor([[1, 12, 20, 15, 22, 18, 25, 2]])
            stress = torch.zeros_like(tokens)
            with torch.inference_mode():
                w_pt, n_pt, _ = m.synthesize(tokens, stress, torch.tensor([tokens.shape[1]]), torch.tensor([0]), direct_vocos=loaded)
                w_pt = w_pt[0, :int(n_pt[0])].numpy()
            export(m, p_onnx, vocos=loaded)
            sess = ort.InferenceSession(str(p_onnx), providers=["CPUExecutionProvider"])
            one = lambda v: np.array([v], np.float32)
            w_ox = sess.run(["audio"], {"tokens": tokens.numpy(), "stress": stress.numpy(),
                                        "voice": np.array([0], np.int64), "speed": one(1.0),
                                        "pitch_shift": one(0.0), "pitch_range": one(1.0)})[0][0]
            self.assertEqual(len(w_pt), len(w_ox))
            self.assertLess(float(np.max(np.abs(w_pt - w_ox))), 1e-4)
            # Long enough utterance carries the EU AI Act mark
            feats = torch.randn(1, c.channels + 3, 280)
            with torch.inference_mode():
                long_w = loaded(feats)[0].numpy()
            self.assertTrue(watermark.detect(long_w)[0])

    def test_flow_mel_vocos_round_trip_watermark_and_onnx(self):
        import onnxruntime as ort
        from tiny_voca.config import Config
        from tiny_voca.export import export
        from tiny_voca.model import TinyVoca
        from tiny_voca.text import SYMBOLS

        torch.manual_seed(2)
        c = Config(speakers=("DE-F", "DE-M"), vocab_size=len(SYMBOLS), channels=32, heads=2, feedforward=64,
                   encoder_layers=1, prosody_layers=1, acoustic_layers=1, predictor_channels=16)
        m = TinyVoca(c).eval()
        fmv = FlowMelVocos(in_channels=c.channels + 3, n_mels=100, flow_dim=32, flow_intermediate_dim=64,
                           prior_layers=1, flow_layers=2, default_steps=2, default_temp=0.0,
                           vocos_dim=32, vocos_layers=2).eval()
        with torch.no_grad():
            fmv.head.out.bias.zero_()
        with tempfile.TemporaryDirectory() as folder:
            p_fm = Path(folder) / "fmv.pt"
            p_onnx = Path(folder) / "fmv.onnx"
            save_flow_mel_vocos(fmv.flow.state_dict(), fmv.state_dict(), p_fm,
                                in_channels=c.channels + 3, flow_dim=32, flow_intermediate_dim=64,
                                prior_layers=1, flow_layers=2, default_steps=2, default_temp=0.0,
                                vocos_size="32x2", step=1)
            loaded = load_vocos(p_fm)
            self.assertIsInstance(loaded, FlowMelVocos)
            tokens = torch.tensor([[1, 12, 20, 15, 22, 18, 25, 2]])
            stress = torch.zeros_like(tokens)
            with torch.inference_mode():
                w_pt, n_pt, _ = m.synthesize(tokens, stress, torch.tensor([tokens.shape[1]]), torch.tensor([0]), direct_vocos=loaded)
                w_pt = w_pt[0, :int(n_pt[0])].numpy()
            export(m, p_onnx, vocos=loaded)
            sess = ort.InferenceSession(str(p_onnx), providers=["CPUExecutionProvider"])
            one = lambda v: np.array([v], np.float32)
            w_ox = sess.run(["audio"], {"tokens": tokens.numpy(), "stress": stress.numpy(),
                                        "voice": np.array([0], np.int64), "speed": one(1.0),
                                        "pitch_shift": one(0.0), "pitch_range": one(1.0)})[0][0]
            self.assertEqual(len(w_pt), len(w_ox))
            self.assertLess(float(np.max(np.abs(w_pt - w_ox))), 1e-4)
            # Also test non-zero temp (4-step stochastic flow) exports & embeds EU AI Act watermark
            loaded.default_steps, loaded.default_temp = 4, 0.667
            p_onnx2 = Path(folder) / "fmv_flow.onnx"
            export(m, p_onnx2, vocos=loaded)
            feats = torch.randn(1, c.channels + 3, 280)
            with torch.inference_mode():
                long_w = loaded(feats)[0].numpy()
            self.assertTrue(watermark.detect(long_w)[0])


if __name__ == "__main__":
    unittest.main()
