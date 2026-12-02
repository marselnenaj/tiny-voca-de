"""The sherpa-onnx export (scripts/export_sherpa.py): eSpeak codepoints as sherpa-onnx 1.x sends them -> tokens.

Runs in a child process with TINY_VOCA_FRONTEND=de, like tests/test_german.py.
"""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

CODE = r"""
import json, random, sys, tempfile
from pathlib import Path
import numpy as np, torch
import export_sherpa as E
from tiny_voca import text as T

chars, single, pair, level = E.tables()
index = {c: i for i, c in enumerate(chars)}
front = E.Front(single, pair, level).eval()

def sherpa_ids(ipa):                        # what sherpa-onnx 1.x sends: ^, then each codepoint followed by the pad
    return [index["^"]] + [i for c in ipa for i in (index[c], index["_"])] + [index["$"]]

def run(ids):
    out = front(torch.tensor([ids], dtype=torch.long), torch.tensor([len(ids)]), torch.tensor([0.667, 1.25, 0.8]), torch.tensor([1]))
    return out

cases = {}
for name, ipa in {"words": "hˈaloː, vˈɛlt.", "joins": "tsˈaɪt nˈɪçts pfˈɛɾt", "ur": "dˈɛ?? vˈɛ???",
                  "stress": "naˈɪf", "empty": ""}.items():
    tokens, stress = E.convert_reference(sherpa_ids(ipa), single, pair, level)
    cases[name] = [[T.SYMBOLS[t] for t in tokens], stress]

agree, rng = True, random.Random(3)
for _ in range(300):
    ids = [rng.randrange(len(chars)) for _ in range(rng.randrange(0, 40))]
    out = run(ids)
    reference = E.convert_reference(ids, single, pair, level)
    agree &= out[0][0].tolist() == reference[0] and out[1][0].tolist() == reference[1]
out = run(sherpa_ids("ja"))
cases["inputs"] = [out[2].tolist(), round(float(out[3]), 3), float(out[4]), float(out[5])]
cases["agree"] = agree

if sys.argv[1] == "onnx":
    import onnxruntime as ort
    path = Path(tempfile.mkdtemp()) / "front.onnx"
    torch.onnx.export(front, (torch.tensor([[1, 5, 6, 2]]), torch.tensor([4]), torch.tensor([0.667, 1.0, 0.8]),
                      torch.tensor([0])), str(path), input_names=["input", "input_lengths", "scales", "sid"],
                      dynamic_axes={"input": {1: "codepoints"}}, opset_version=E.OPSET, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    same = True
    for ipa in ("hˈaloː, vˈɛlt.", "tsˈaɪt nˈɪçts", "dˈɛ??", ""):
        ids = sherpa_ids(ipa)
        got = session.run(None, {"input": np.array([ids]), "input_lengths": np.array([len(ids)]),
                                 "scales": np.array([0.667, 1.0, 0.8], np.float32), "sid": np.array([0])})
        reference = E.convert_reference(ids, single, pair, level)
        same &= got[0][0].tolist() == reference[0] and got[1][0].tolist() == reference[1]
    cases["onnx"] = same
print(json.dumps(cases, ensure_ascii=False))
"""


def run(mode):
    done = subprocess.run([sys.executable, "-c", CODE, mode], capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "TINY_VOCA_FRONTEND": "de",
                               "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "scripts")])})
    if done.returncode:
        raise AssertionError(done.stderr[-3000:])
    return json.loads(done.stdout)


class SherpaFrontTests(unittest.TestCase):
    def test_codepoints_become_the_models_phonemes(self):
        out = run("plain")
        self.assertEqual(out["words"], [["<bos>", "h", "a", "l", "oː", ",", "v", "ɛ", "l", "t", ".", "<eos>"],
                                        [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]])
        # Pairs join (ts, aɪ, ç from c + combining cedilla, pf), and eSpeak's "??" is ʊɐ, before a real "?".
        self.assertEqual(out["joins"][0][1:-1], ["ts", "aɪ", "t", "<sp>", "n", "ɪ", "ç", "ts", "<sp>", "pf", "ɛ", "ɾ", "t"])
        self.assertEqual(out["ur"][0][1:-1], ["d", "ɛ", "ʊɐ", "<sp>", "v", "ɛ", "ʊɐ", "?"])
        # A stress mark is a syllable boundary: a + ɪ do not join into aɪ across it.
        self.assertEqual(out["stress"], [["<bos>", "n", "a", "ɪ", "f", "<eos>"], [0, 0, 0, 1, 0, 0]])
        self.assertEqual(out["empty"][0], ["<bos>", ".", "<eos>"])           # never an empty input for the model
        self.assertTrue(out["agree"])                                           # the graph does what the reference does
        self.assertEqual(out["inputs"], [[1], 0.8, 0.0, 1.0])                   # sid -> voice, 1 / length_scale -> speed

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("onnx"), "needs onnx")
    def test_the_exported_graph_matches(self):
        self.assertTrue(run("onnx")["onnx"])


if __name__ == "__main__":
    unittest.main()
