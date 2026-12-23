"""respell_de against the shared cases in tests/fixtures/respell-de.json, and revision 2 of the German front end.

The cases need no eSpeak: the fixture carries eSpeak's answers for the compound words. The front-end test at the end
starts a child process with TINY_VOCA_FRONTEND=de (the German symbol table is chosen at import) and skips without
espeakng-loader.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from tiny_voca import respell_de as R

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "respell-de.json").read_text(encoding="utf-8"))


def ipa(word):
    return FIXTURE["ipa"].get(word, "")


class RespellTests(unittest.TestCase):
    def test_shared_cases(self):
        for text, expected in FIXTURE["cases"]:
            self.assertEqual(R.respell(text, ipa), expected, text)

    def test_compound_only_where_espeak_says_s(self):
        self.assertEqual(R.compounds("Bahnsteig", lambda w: "b_ˈɑː_n_s_t_aɪ_k"), "Bahn-steig")
        self.assertEqual(R.compounds("Bahnsteig", lambda w: "b_ˈɑː_n_ʃ_t_aɪ_k"), "Bahnsteig")
        self.assertEqual(R.compounds("Schwester", lambda w: "ʃ_v_ˈɛ_s_t_ɜ"), "Schwester")

    def test_german_words_stay(self):
        for text in ("Die Daten sind weg.", "Der Start war gut.", "Not macht erfinderisch.", "Die Post ist da.",
                     "Der Ofen ist heiß.", "Wie ist die Note?", "Die Branche wächst.", "Er ging fort."):
            self.assertEqual(R.denglisch(text), text)

    def test_participles_and_endings(self):
        self.assertEqual(R.denglisch("gecancelt"), "gekänßelt")
        self.assertEqual(R.denglisch("upgedatet"), "app-gedehtet")
        self.assertEqual(R.denglisch("Updates"), "Apdehts")
        self.assertEqual(R.denglisch("gestreamt"), "[[ɡ_ə_s_t_ɾ_ˈiː_m_t]]")
        self.assertEqual(R.denglisch("Online-Meeting"), "Onlain-Mieting")

    def test_past_tense_of_phoneme_stems_with_t_or_d(self):
        self.assertEqual(R.denglisch("Wir skaten gern."), "Wir [[s_k_ˈeː_t_ə_n]] gern.")
        self.assertEqual(R.denglisch("Wir skateten gestern."), "Wir [[s_k_ˈeː_t_ə_t_ə_n]] gestern.")
        self.assertEqual(R.denglisch("Er skatete."), "Er [[s_k_ˈeː_t_ə_t_ə]].")
        self.assertEqual(R.denglisch("Wir upgradeten gestern."), "Wir [[ˈa_p_ɡ_ɾ_eː_d_ə_t_ə_n]] gestern.")

    def test_sounds(self):
        self.assertEqual(R.sounds("Hmmm, hahaha und Pffff."), "[[h_m]], Ha-Ha-Ha und [[p_f]].")
        self.assertEqual(R.sounds("Ohm und Humm"), "Ohm und Humm")


@unittest.skipUnless(importlib.util.find_spec("espeakng_loader"), "needs espeakng-loader")
class RevisionTests(unittest.TestCase):
    def run_child(self, code, revision):
        env = {**os.environ, "TINY_VOCA_FRONTEND": "de", "TINY_VOCA_DE_REVISION": str(revision),
               "TINY_VOCA_ESPEAK": "native", "PYTHONPATH": os.pathsep.join(sys.path)}
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout

    def test_revision_two(self):
        code = ("from tiny_voca.text import phonemize, frontend_fingerprint\n"
                "p = phonemize('Der Bahnsteig, hmm.')\n"
                "print(' '.join(p.symbols)); print(list(p.stress)); print(frontend_fingerprint())")
        one = self.run_child(code, 1).splitlines()
        two = self.run_child(code, 2).splitlines()
        self.assertNotEqual(one[2], two[2])
        self.assertIn("n ʃ t aɪ", two[0])
        self.assertIn("h m", two[0])
        self.assertNotIn("ʃ", one[0])
        stress = eval(two[1])
        self.assertEqual(stress.count(1), 1)          # "der" and "hmm" carry none, Bahnsteig one main stress


if __name__ == "__main__":
    unittest.main()
