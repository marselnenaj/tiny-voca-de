"""The German front end: text normalisation, sentence splitting and the two eSpeak NG back ends.

The German symbol table is chosen at import time, so these checks run in a child process with
TINY_VOCA_FRONTEND=de.
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def german(code, **env):
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", check=True,
                          env={**os.environ, "TINY_VOCA_FRONTEND": "de", "PYTHONPATH": str(ROOT / "src"), **env})
    return json.loads(done.stdout)


class GermanTextTests(unittest.TestCase):
    def test_numbers_dates_and_abbreviations_are_spelled_out(self):
        cases = {
            "Am 3. Mai um 18:30 Uhr.": "Am dritten Mai um achtzehn Uhr dreißig.",
            "Das kostet ca. 20 €.": "Das kostet circa 20 Euro.",
            "z. B. Nr. 5": "zum Beispiel Nummer 5",
        }
        out = german("import json; from tiny_voca.text_de import normalize_de; "
                     f"print(json.dumps([normalize_de(t) for t in {list(cases)!r}]))")
        self.assertEqual(out, list(cases.values()))

    def test_sentences_do_not_break_after_ordinals_or_abbreviations(self):
        cases = {
            "Alles klar. Am 3. Mai um 18:30 Uhr.": ["Alles klar.", "Am 3. Mai um 18:30 Uhr."],
            "Das kostet ca. 20 Euro, z. B. im Laden Nr. 5.": ["Das kostet ca. 20 Euro, z. B. im Laden Nr. 5."],
            "Gut. Übermorgen geht es weiter.": ["Gut.", "Übermorgen geht es weiter."],
            "Das war's. 5 Leute kamen.": ["Das war's.", "5 Leute kamen."],
            "Dr. Meier kommt. Er sagte „Hallo.“ Dann ging er.": ["Dr. Meier kommt.", "Er sagte „Hallo.“", "Dann ging er."],
            # known trade-off: a number with a full stop counts as an ordinal, also at the end of a sentence
            "Das war 2024. Danach kam mehr.": ["Das war 2024. Danach kam mehr."],
        }
        out = german("import json; from tiny_voca.infer import sentences, finished; "
                     f"print(json.dumps([sentences(finished(t)) for t in {list(cases)!r}]))")
        self.assertEqual(out, list(cases.values()))

    def test_a_short_answer_before_a_comma_ends_with_a_full_stop(self):
        cases = {
            "Mach ich, ich vergrößere die Überschrift.": ["Mach ich.", "ich vergrößere die Überschrift."],
            "Alles klar, das kommt gleich. Erledigt, der Link ist drin": ["Alles klar.", "das kommt gleich.",
                                                                          "Erledigt.", "der Link ist drin."],
            "Mach ich, sobald du willst.": ["Mach ich, sobald du willst."],
            "Gerne, wenn du magst.": ["Gerne, wenn du magst."],
            "Ja, das stimmt.": ["Ja, das stimmt."],
            "Mach ich gern, danke.": ["Mach ich gern, danke."],
        }
        code = ("import json; from tiny_voca.textsplit import sentences, finished, Chunker\n"
                "def fed(t, n):\n"
                "    c = Chunker(); out = []\n"
                "    for i in range(0, len(t), n): out += c.feed(t[i:i + n])\n"
                "    return out + c.close()\n"
                f"cases = {list(cases)!r}\n"
                "print(json.dumps([[sentences(finished(t))] + [fed(t, n) for n in (1, 4, len(t))] for t in cases]))")
        for (text, expected), (whole, *streamed) in zip(cases.items(), german(code)):
            self.assertEqual(whole, expected, text)
            for pieces in streamed:                    # streaming cuts a first clause off ("Ja,"), with its comma
                self.assertEqual(" ".join(pieces), " ".join(expected), text)
                self.assertEqual(pieces[0], expected[0] if len(expected) > 1 else text.split(", ")[0] + ",", text)


PIECES = ["ich schreibe einen kürzeren Titel", "durch den Wald", "Alles klar ich mache die Schrift etwas größer"]
EXPECTED = ["_ɪ_ç ʃ_r_ˈaɪ_b_ə _ˌaɪ_n_ə_n k_ˈy_ɾ_ts_ə_r_ə_n t_ˈiː_t_ə_l", "d_ʊɐ_ç d_eː_n v_ˈa_l_t",
            "_ˈa_l_ə_s k_l_ˈɑː_ɾ _ɪ_ç m_ˈa_x_ə d_iː ʃ_r_ˈɪ_f_t _ˈɛ_t_v_ɑː_s ɡ_ɾ_ˈøː_s_ɜ"]
ASK = f"import json; from tiny_voca.text_de import espeak_ipa_many; print(json.dumps(espeak_ipa_many({PIECES!r})))"


class GermanPhonemeTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("espeakng_loader"), "needs espeakng-loader")
    def test_native_espeak_writes_like_the_training_build(self):
        self.assertEqual(german(ASK, TINY_VOCA_ESPEAK="native"), EXPECTED)

    @unittest.skipUnless(shutil.which("node") and (ROOT / "node_modules" / "espeak-ng").is_dir(), "needs node and npm install")
    def test_the_training_build(self):
        self.assertEqual(german(ASK, TINY_VOCA_ESPEAK="wasm"), EXPECTED)

    def test_load_model_auto_matches_german_revision(self):
        code = (
            "import json, tempfile; from pathlib import Path\n"
            "from tiny_voca.config import Config\n"
            "from tiny_voca.model import TinyVoca\n"
            "from tiny_voca.text import de_revision, set_de_revision\n"
            "from tiny_voca.train import export_model\n"
            "from tiny_voca.infer import load_model\n"
            "c = Config(speakers=('DE-F',), vocab_size=62, channels=32, heads=2, feedforward=64, encoder_layers=1, prosody_layers=1, acoustic_layers=1, predictor_channels=16)\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    p = Path(d) / 'v2.pt'\n"
            "    set_de_revision(2); export_model(TinyVoca(c).eval(), p, 1, 'ann')\n"
            "    set_de_revision(1); load_model(p)\n"
            "    print(json.dumps(de_revision()))\n"
        )
        self.assertEqual(german(code), 2)


if __name__ == "__main__":
    unittest.main()
