"""Tests for German front end revision 3: 12 human conversational styles and 14 paralinguistic vocalizations."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run_de(code, revision=3):
    env = {**os.environ, "TINY_VOCA_FRONTEND": "de", "TINY_VOCA_DE_REVISION": str(revision),
           "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", check=True, env=env)
    return json.loads(done.stdout)


class ExpressiveGermanTests(unittest.TestCase):
    def test_v01_and_v02_fingerprints_unchanged(self):
        fp1 = run_de("import json; from tiny_voca.text import frontend_fingerprint; print(json.dumps(frontend_fingerprint()))", 1)
        fp2 = run_de("import json; from tiny_voca.text import frontend_fingerprint; print(json.dumps(frontend_fingerprint()))", 2)
        fp3 = run_de("import json; from tiny_voca.text import frontend_fingerprint; print(json.dumps(frontend_fingerprint()))", 3)
        self.assertEqual(fp1, "4f2ca0fb06a17287511e06ba580ffd844655a234f518f9c3503ea49abdb15708")
        self.assertEqual(fp2, "2b5f26ed20912bde4134f5c9554d172e19bbb3cb5ace571a9d5dac87737b823b")
        self.assertNotEqual(fp3, fp2)

    def test_style_and_paralinguistic_parsing(self):
        code = """
import json
from tiny_voca.expressive_de import ENABLED_PARALINGUISTICS, PARALINGUISTICS, STYLES, extract_style, extract_paralinguistic_placeholders
from tiny_voca.text import SYMBOLS, phonemize, PARALINGUISTIC_SET

style1, clean1 = extract_style("[begeistert] [lacht] Das ist super!")
style2, clean2 = extract_style("[flüstert] Psst, [ähm] hör mal zu.")
style3, clean3 = extract_style("(lacht) Alles gut.")
p_lead = phonemize("[lacht] Okay!")
p_mid = phonemize("Das war [puh] knapp.")
p_disabled = phonemize("Das war [seufzt] [gähnt] clever!")
p_clever = phonemize("clever")
p_mb = phonemize("Megabyte")
p_off = phonemize("offline")
p_damit_end = phonemize("Was bauen wir damit?")
p_damit_conj = phonemize("damit es klappt")
p_solo = phonemize("[ähm]")
p_all = phonemize(" ".join(ENABLED_PARALINGUISTICS))
print(json.dumps({
    "n_styles": len(STYLES),
    "n_paras": len(PARALINGUISTICS),
    "n_enabled": len(ENABLED_PARALINGUISTICS),
    "vocab": len(SYMBOLS),
    "s1": [style1, clean1],
    "s2": [style2, clean2],
    "s3": [style3, clean3],
    "lead_has_laugh": "<laugh>" in p_lead.symbols,
    "mid_has_relief": "<relief>" in p_mid.symbols,
    "disabled_stripped": "<sigh>" not in p_disabled.symbols and "<yawn>" not in p_disabled.symbols,
    "clever_syms": list(p_clever.symbols),
    "clever_stress": list(p_clever.stress),
    "mb_syms": list(p_mb.symbols),
    "mb_stress": list(p_mb.stress),
    "off_syms": list(p_off.symbols),
    "off_stress": list(p_off.stress),
    "damit_end_tail": list(zip(p_damit_end.symbols[-7:-2], p_damit_end.stress[-7:-2])),
    "damit_conj_head": list(zip(p_damit_conj.symbols[1:6], p_damit_conj.stress[1:6])),
    "solo_syms": list(p_solo.symbols),
    "enabled_count": sum(1 for s in p_all.symbols if s in PARALINGUISTIC_SET),
}))
"""
        out = run_de(code, 3)
        self.assertEqual(out["n_styles"], 12)
        self.assertEqual(out["n_paras"], 14)
        self.assertEqual(out["n_enabled"], 3)
        self.assertEqual(out["vocab"], 76)
        self.assertEqual(out["s1"], ["excited", "[lacht] Das ist super!"])
        self.assertEqual(out["s2"], ["whisper", "Psst, [ähm] hör mal zu."])
        self.assertEqual(out["s3"], ["neutral", "(lacht) Alles gut."])
        self.assertTrue(out["lead_has_laugh"])
        self.assertTrue(out["mid_has_relief"])
        self.assertTrue(out["disabled_stripped"])
        self.assertEqual(out["clever_syms"], ["<bos>", "k", "l", "ɛ", "v", "ɜ", "<eos>"])
        self.assertEqual(out["clever_stress"], [0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(out["mb_syms"], ["<bos>", "m", "eː", "ɡ", "a", "b", "aɪ", "t", "<eos>"])
        self.assertEqual(out["mb_stress"], [0, 0, 1, 0, 0, 0, 2, 0, 0])
        self.assertEqual(out["off_syms"], ["<bos>", "ɔ", "f", "l", "aɪ", "n", "<eos>"])
        self.assertEqual(out["off_stress"], [0, 1, 0, 0, 2, 0, 0])
        self.assertEqual(out["damit_end_tail"], [["d", 0], ["ɑː", 1], ["m", 0], ["ɪ", 0], ["t", 0]])
        self.assertEqual(out["damit_conj_head"], [["d", 0], ["ɑː", 0], ["m", 0], ["ɪ", 1], ["t", 0]])
        self.assertEqual(out["solo_syms"], ["<bos>", "<uhm>", "<eos>"])
        self.assertEqual(out["enabled_count"], 3)

    def test_paralinguistic_alignment_spans(self):
        code = """
import json, numpy as np
from tiny_voca.align import AlignmentSettings, assemble
settings = AlignmentSettings()
# 1. Standalone: 100 frames, silent 0..10 and 85..99
silent = np.zeros(100, dtype=bool); silent[:10] = True; silent[85:] = True
d_solo = assemble(("<bos>", "<laugh>", "<eos>"), [], 100, silent, 256, 24000, settings)
# 2. Leading laugh before 2 phones (emissions at 0.50s and 0.70s -> frames ~47 and ~66)
silent2 = np.zeros(100, dtype=bool); silent2[:5] = True; silent2[90:] = True
d_lead = assemble(("<bos>", "<laugh>", "a", "t", "<eos>"), [(25, 27), (35, 37)], 100, silent2, 256, 24000, settings)
# 3. Trailing sigh after 2 phones
d_trail = assemble(("<bos>", "a", "t", "<sigh>", "<eos>"), [(10, 12), (20, 22)], 100, silent2, 256, 24000, settings)
# 4. Interior gasp between 2 phones
d_mid = assemble(("<bos>", "a", "<gasp>", "t", "<eos>"), [(10, 12), (35, 37)], 100, silent2, 256, 24000, settings)
print(json.dumps({
    "solo": d_solo.tolist(),
    "lead": d_lead.tolist(),
    "trail": d_trail.tolist(),
    "mid": d_mid.tolist(),
}))
"""
        out = run_de(code, 3)
        self.assertEqual(sum(out["solo"]), 100)
        self.assertEqual(out["solo"], [10, 75, 15])
        self.assertEqual(sum(out["lead"]), 100)
        self.assertGreater(out["lead"][1], 20)
        self.assertEqual(sum(out["trail"]), 100)
        self.assertGreater(out["trail"][3], 20)
        self.assertEqual(sum(out["mid"]), 100)
        self.assertGreater(out["mid"][2], 15)

    def test_model_branch_and_onnx_export_with_styles(self):
        code = """
import json, tempfile, torch, numpy as np, onnxruntime as ort
from pathlib import Path
from tiny_voca.config import Config
from tiny_voca.expressive_de import STYLES
from tiny_voca.model import TinyVoca
from tiny_voca.train import load_compatible, export_model
from tiny_voca.export import export
from tiny_voca.infer import load_model, speak_text

c_old = Config(speakers=("DE-F", "DE-M"), vocab_size=62, channels=32, heads=2, feedforward=64,
               encoder_layers=1, prosody_layers=1, acoustic_layers=1, predictor_channels=16)
c_new = Config(speakers=("DE-F", "DE-M"), styles=STYLES, vocab_size=76, channels=32, heads=2, feedforward=64,
               encoder_layers=1, prosody_layers=1, acoustic_layers=1, predictor_channels=16)
m_old = TinyVoca(c_old).eval()
m_new = TinyVoca(c_new).eval()
report = load_compatible(m_new, m_old.state_dict())

# Neutral style on branched model must match old model on shared tokens!
tokens = torch.tensor([[1, 20, 40, 2]])
stress = torch.zeros_like(tokens)
lengths = torch.tensor([4])
spk = torch.tensor([0])
w_old, _, _ = m_old.synthesize(tokens, stress, lengths, spk, seed=1)
w_new, _, _ = m_new.synthesize(tokens, stress, lengths, spk, seed=1, styles=torch.tensor([0]))
max_diff = float((w_old - w_new).abs().max())

# Export to ONNX and run with style input (including whisper)
with tempfile.TemporaryDirectory() as d:
    p_pt = Path(d) / "m.pt"
    p_onnx = Path(d) / "m.onnx"
    export_model(m_new, p_pt, 10, "ann")
    restored = load_model(p_pt)
    w_sp, _ = speak_text(restored, "[flüstert] [lacht] Hallo!", "DE-F")
    export(restored, p_onnx)
    sess = ort.InferenceSession(str(p_onnx), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    one = lambda v: np.array([v], np.float32)
    out_audio = sess.run(["audio"], {
        "tokens": np.array([[1, 62, 20, 40, 2]], np.int64),
        "stress": np.zeros((1, 5), np.int64),
        "voice": np.array([0], np.int64),
        "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0),
        "style": np.array([STYLES.index("whisper")], np.int64),
    })[0]
print(json.dumps({
    "grown": report["grown"],
    "new": sorted(report["new"]),
    "max_diff": max_diff,
    "in_names": in_names,
    "speak_len": len(w_sp),
    "onnx_len": int(out_audio.shape[-1]),
}))
"""
        out = run_de(code, 3)
        self.assertEqual(out["grown"], ["tokens.weight"])
        self.assertEqual(out["new"], ["frame_styles.weight", "styles.weight"])
        self.assertLess(out["max_diff"], 1e-5)
        self.assertIn("style", out["in_names"])
        self.assertGreater(out["speak_len"], 0)
        self.assertGreater(out["onnx_len"], 0)


if __name__ == "__main__":
    unittest.main()
