"""Streaming: text that arrives piece by piece comes out as pieces to speak as soon as they are complete.

No phonemizer is needed: the model tests put the small one from test_infer in its place.
"""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tiny_voca import infer
from tiny_voca.infer import PEAK, speak_text
from tiny_voca.lead_in import KEEP_SECONDS, lead_in, trim_lead_in
from tiny_voca.stream import Chunker, speak_stream
from test_infer import model, phonemize


def chunk(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]


def run(chunks, first_clause=True):
    """Every piece the chunker lets out, and after which input chunk it came."""
    chunker = Chunker(first_clause)
    out = []
    for i, piece in enumerate(chunks):
        out += [(i, p) for p in chunker.feed(piece)]
    out += [(len(chunks), p) for p in chunker.close()]
    return out


class ChunkerTests(unittest.TestCase):
    def test_first_clause_then_whole_sentences(self):
        text = "Hm, good question. The answer is short, really. And then"
        for size in (1, 3, 7, len(text)):
            pieces = [p for _, p in run(chunk(text, size))]
            self.assertEqual(pieces, ["Hm,", "good question.", "The answer is short, really.", "And then."], size)

    def test_without_first_clause(self):
        pieces = [p for _, p in run(chunk("Hm, good question. Next one", 4), first_clause=False)]
        self.assertEqual(pieces, ["Hm, good question.", "Next one."])

    def test_pieces_come_out_as_soon_as_they_are_complete(self):
        chunks = ["Well", ", ", "this", " is it. ", "Th", "en more."]
        self.assertEqual(run(chunks), [(1, "Well,"), (4, "this is it."), (6, "Then more.")])

    def test_a_sentence_is_complete_only_when_the_next_one_starts(self):
        chunker = Chunker()
        self.assertEqual(chunker.feed("It costs 3.5 euros. "), [])        # could still go on in lower case
        self.assertEqual(chunker.feed("it really does. "), [])
        self.assertEqual(chunker.feed("Yes"), ["It costs 3.5 euros. it really does."])
        self.assertEqual(chunker.close(), ["Yes."])

    def test_only_the_first_clause_is_cut_off(self):
        pieces = [p for _, p in run(["One. Two, three, four. Five"])]
        self.assertEqual(pieces, ["One.", "Two, three, four.", "Five."])

    def test_abbreviations_do_not_end_a_sentence(self):
        pieces = [p for _, p in run(chunk("Dr. Smith said it. Then he left", 5))]
        self.assertEqual(pieces, ["Dr. Smith said it.", "Then he left."])

    def test_marks_alone_and_empty_text(self):
        self.assertEqual(run(["", " ", "\n"]), [])
        self.assertEqual([p for _, p in run(["..., ", "Okay."])], ["Okay."])


@patch.object(infer, "phonemize", phonemize)
class SpeakStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_each_piece_is_read_like_speak_text(self):
        network = model()
        text = "Hm, good question. The second one follows! XD. Third?"
        spoken = list(speak_stream(network, chunk(text, 4), "F2"))
        self.assertEqual([t for t, _ in spoken], ["Hm,", "good question.", "The second one follows!", "Third?"])
        for seed, (piece, wave) in enumerate(spoken):          # "XD." says nothing and is skipped without a seed
            expected, _ = speak_text(network, piece, "F2", seed=seed)
            if seed == 0:                                       # the answer starts without its leading silence
                expected = trim_lead_in(expected)
            torch.testing.assert_close(wave, expected, rtol=0, atol=0)
            self.assertLessEqual(float(wave.abs().max()), PEAK + 1e-6)

    def test_peak_none_keeps_the_model_level(self):
        network = model()
        (piece, wave), = speak_stream(network, ["Just one."], "M2", peak=None, trim_start=False)
        expected, _ = speak_text(network, piece, "M2", peak=None)
        torch.testing.assert_close(wave, expected, rtol=0, atol=0)


class LeadInTests(unittest.TestCase):
    def test_silence_before_the_first_sound_is_cut_to_keep_seconds(self):
        rate = 24000
        sound = np.sin(np.arange(rate // 2) * 0.3).astype(np.float32) * 0.5
        wave = np.concatenate((np.zeros(int(0.3 * rate), np.float32), sound))
        self.assertEqual(lead_in(wave, rate), int(0.3 * rate) - int(KEEP_SECONDS * rate))
        self.assertEqual(len(trim_lead_in(wave, rate)), len(sound) + int(KEEP_SECONDS * rate))
        quiet = np.concatenate((np.zeros(7200, np.float32), sound * 1e-2, sound))      # a soft onset (-40 dB) is sound too
        self.assertEqual(lead_in(quiet, rate), 7200 - int(KEEP_SECONDS * rate))
        self.assertEqual(lead_in(sound, rate), 0)
        self.assertEqual(lead_in(np.zeros(1000, np.float32), rate), 0)
        self.assertEqual(len(trim_lead_in(torch.from_numpy(wave), rate)), len(sound) + int(KEEP_SECONDS * rate))


if __name__ == "__main__":
    unittest.main()
