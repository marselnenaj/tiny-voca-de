"""spell_de against the shared cases in tests/fixtures/spell-de.json (the same file checks the other ports)."""
import json
from pathlib import Path
import re
import unittest

from tiny_voca.spell_de import cardinal, ordinal, spell_de

CASES = json.loads((Path(__file__).parent / "fixtures" / "spell-de.json").read_text(encoding="utf-8"))["cases"]


class SpellTests(unittest.TestCase):
    def test_shared_cases(self):
        for text, expected in CASES:
            self.assertEqual(spell_de(text), expected, text)

    def test_no_digit_is_left(self):
        for n in (0, 9, 10, 99, 101, 999, 1000, 1999, 2000, 99_999, 123_456, 1_000_001, 987_654_321_012):
            for text in (str(n), f"{n} Leute", f"{n:,}".replace(",", ".")):
                self.assertIsNone(re.search(r"\d", spell_de(text)), text)

    def test_numbers(self):
        self.assertEqual(cardinal(1_000_000), "eine Million")
        self.assertEqual(cardinal(2_000_001), "zwei Millionen eins")
        self.assertEqual(cardinal(1_001_000_000), "eine Milliarde eine Million")
        self.assertEqual([ordinal(n) for n in (1, 3, 7, 8, 13, 20, 101)],
                         ["erste", "dritte", "siebte", "achte", "dreizehnte", "zwanzigste", "einhunderterste"])
        self.assertEqual(ordinal(1_000_000, "en"), "millionsten")


if __name__ == "__main__":
    unittest.main()
