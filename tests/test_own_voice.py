"""Training a new voice: recordings folders in, voices matched by name, slim training checkpoints."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from tiny_voca.infer import load_model
from tiny_voca.train import remap_voices, voice_sources
from helpers import small_config, write_annotations

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VoiceTableTests(unittest.TestCase):
    def test_voices_are_matched_by_name_and_new_ones_start_from_a_chosen_voice(self):
        table = torch.tensor([[1.0, 1.0], [3.0, 5.0]])
        state = {"model.voices.weight": table, "model.frame_voices.weight": table * 10, "other": torch.zeros(1)}
        out = remap_voices(state, ["A", "B"], ["B", "NEW", "MEAN"], {"NEW": "A"})
        torch.testing.assert_close(out["model.voices.weight"], torch.tensor([[3.0, 5.0], [1.0, 1.0], [2.0, 3.0]]))
        torch.testing.assert_close(out["model.frame_voices.weight"], out["model.voices.weight"] * 10)
        self.assertIs(out["other"], state["other"])
        self.assertEqual(voice_sources(["NEW=A"], ["A", "B"], ["A", "NEW"]), {"NEW": "A"})
        for bad in ("NEW=C", "A=B", "NEW", "OTHER=A"):
            with self.assertRaisesRegex(ValueError, "NEW=OLD"):
                voice_sources([bad], ["A", "B"], ["A", "NEW"])


class RecordingsFolderTests(unittest.TestCase):
    def test_folders_are_read_in_ljspeech_layout_and_split_by_sentence_across_voices(self):
        prepare = load_tool("prepare_de", ROOT / "tools/prepare_de.py")
        tone = 0.1 * np.sin(np.arange(4800) / 10)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for voice in ("anna", "ben"):
                (root / voice / "wavs").mkdir(parents=True)
                lines = []
                for i in range(30):
                    name = f"{voice}{i:03d}"
                    if i == 0:
                        sf.write(root / voice / f"{name}.flac", tone, 24000)       # next to metadata.csv, any audio type
                    else:
                        sf.write(root / voice / "wavs" / f"{name}.wav", tone, 24000)
                    spoken = f"Das ist Satz Nummer {i}." if voice == "anna" or i < 25 else f"Ben sagt {i}."
                    lines.append(f"{name}|{spoken}" + ("|Das ist Satz Nummer null." if i == 0 else ""))
                (root / voice / "metadata.csv").write_text("﻿" + "\n".join(lines) + "\n", encoding="utf-8")
            rows = list(prepare.folder_rows(root / "anna", "ANNA")) + list(prepare.folder_rows(root / "ben", "BEN"))
            self.assertEqual(len(rows), 60)
            self.assertEqual(rows[0]["id"], "ANNA-anna000")
            self.assertTrue(rows[0]["file"].endswith("anna000.flac"))
            self.assertEqual(rows[0]["text"], "Das ist Satz Nummer null.")              # the normalized column wins
            splits = list(prepare.folder_splits(rows))
            by_text = {}
            for row, split in splits:
                by_text.setdefault(row["text"], set()).add(split)
            self.assertTrue(all(len(found) == 1 for found in by_text.values()))        # one sentence, one split, both voices
            counts = {name: sum(split == name for _, split in splits) for name in ("train", "validation", "test")}
            self.assertGreaterEqual(counts["validation"], 2)
            self.assertGreaterEqual(counts["test"], 2)
            self.assertEqual(sum(counts.values()), 60)
            (root / "ben" / "wavs" / "ben007.wav").unlink()
            with self.assertRaisesRegex(SystemExit, "no audio for 'ben007'"):
                list(prepare.folder_rows(root / "ben", "BEN"))
            # Sentences that the synthetic set already put into a split keep it.
            fixed = {prepare.sentence_key("Das ist Satz Nummer 5."): "test", prepare.sentence_key("Das ist Satz Nummer 6."): "train"}
            pinned = {row["text"]: split for row, split in prepare.folder_splits(rows, fixed)}
            self.assertEqual(pinned["Das ist Satz Nummer 5."], "test")
            self.assertEqual(pinned["Das ist Satz Nummer 6."], "train")
            with self.assertRaisesRegex(SystemExit, "at least 20"):
                list(prepare.folder_splits(rows[:10]))


class FineTuneCliTests(unittest.TestCase):
    def test_branch_from_a_slim_checkpoint_into_a_new_voice_list(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            train = write_annotations(root, c, "train")
            validation = write_annotations(root, c, "validation")
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

            def run(config, arguments, expect=0):
                result = subprocess.run(
                    [sys.executable, "-m", "tiny_voca.train", "--train", str(train), "--validation", str(validation),
                     "--config", str(config), "--device", "cpu", "--batch-frames", "200", "--max-batch", "2", "--save-every", "1",
                     "--gan-start", "1", "--warmup", "2", "--teacher-hold", "1", "--teacher-ramp", "1", "--crop-samples", "4096",
                     "--crops", "1", "--validation-size", "2", "--max-seconds", "300"] + arguments,
                    capture_output=True, text=True, env=env, timeout=600)
                self.assertEqual(result.returncode != 0, expect != 0, result.stdout + result.stderr)
                return result
            run(root / "config.json", ["--output", str(root / "base"), "--steps", "2"])
            subprocess.run([sys.executable, str(ROOT / "scripts/slim_checkpoint.py"), str(root / "base/last.pt"), str(root / "slim.pt")],
                           check=True, capture_output=True, env=env)
            slim = torch.load(root / "slim.pt", weights_only=True)
            self.assertNotIn("optimizer", slim)
            self.assertLess((root / "slim.pt").stat().st_size, (root / "base/last.pt").stat().st_size)
            # One voice kept by name, one new voice started from the old second voice.
            renamed = {**c.to_dict(), "speakers": [c.speakers[0], "NEW"]}
            (root / "renamed.json").write_text(json.dumps(renamed))
            rows = [json.loads(line) for line in train.read_text().splitlines()]
            for manifest in (train, validation):
                text = manifest.read_text().replace(f'"speaker": "{c.speakers[1]}"', '"speaker": "NEW"')
                manifest.write_text(text)
            self.assertTrue(any(r["speaker"] == c.speakers[1] for r in rows))
            failed = run(root / "renamed.json", ["--output", str(root / "plain"), "--steps", "3", "--init-from", str(root / "base/inference.pt")],
                         expect=1)
            self.assertIn("exported for inference", failed.stderr)
            failed = run(root / "renamed.json", ["--output", str(root / "voices"), "--steps", "3", "--voice-init", "NEW=nobody",
                                                 "--init-from", str(root / "slim.pt")], expect=1)
            self.assertIn("NEW=OLD", failed.stderr)
            run(root / "renamed.json", ["--output", str(root / "voices"), "--steps", "3", "--voice-init", f"NEW={c.speakers[1]}",
                                        "--init-from", str(root / "slim.pt")])
            branch = torch.load(root / "voices/last.pt", weights_only=True)
            loaded = branch["recipe"]["branched_from"]["loaded"]
            self.assertEqual(loaded["voices"], {"from": list(c.speakers), "to": [c.speakers[0], "NEW"], "init": {"NEW": c.speakers[1]}})
            self.assertTrue(loaded["critics"])
            self.assertFalse(loaded["optimizer"])
            self.assertEqual(branch["step"], 3)
            self.assertEqual(load_model(root / "voices/inference.pt").config.speakers, (c.speakers[0], "NEW"))
            # Without --init-from, a changed voice list is still refused.
            failed = run(root / "renamed.json", ["--output", str(root / "voices"), "--steps", "4", "--resume", str(root / "base/last.pt")],
                         expect=1)
            self.assertIn("different model configuration", failed.stderr)


if __name__ == "__main__":
    unittest.main()
