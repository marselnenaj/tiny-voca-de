"""tiny-voca-de as a Piper-style voice for sherpa-onnx 1.x, for example the SherpaTTS app on Android.

sherpa-onnx 1.x phonemizes the text with its own eSpeak NG and hands a Piper model one id per IPA codepoint, with a
pad id after each, ``^`` and ``$`` around every sentence, stress marks in front of the stressed vowel and spaces
between words. tiny-voca-de reads whole phonemes (``ts``, ``aɪ``, ``eː`` ...) with stress as a parallel input.
This script puts a small graph in front of the released model that does that conversion:

    input (codepoint ids) -> drop pad/^/$ -> stress marks to the next codepoint -> join codepoint pairs into one
    phoneme (left to right, never across a stress mark) -> eSpeak phonemes outside the inventory to their stand-in
    (the same table as text.canonical; "??" is eSpeak's ʊɐ) -> spaces only between words -> <bos> ... <eos>
    -> the release graph

The release graph runs unchanged, so the AI-generated mark (watermark.py) stays in the audio.
Writes ``model.onnx`` and ``tokens.txt``; sherpa-onnx also needs its ``espeak-ng-data`` (the apps ship it).

    TINY_VOCA_FRONTEND=de PYTHONPATH=src python scripts/export_sherpa.py tiny-voca-de.onnx out-dir

sherpa-onnx 2.x no longer contains eSpeak NG and cannot read this text by itself.

Differences to ``tiny_voca.infer``: sherpa's eSpeak NG build differs slightly from the training build, the German
normalizer (dates, abbreviations, units) does not run, and ``t s`` cannot be told apart from ``ts`` without eSpeak's
phoneme separators. ``scripts/check_sherpa.py`` measures how often the tokens still match.
"""
import argparse
from pathlib import Path
import unicodedata

import numpy as np
import onnx
import onnx.compose
import torch

from tiny_voca import text as T

PAD, BOS_CP, EOS_CP, SPACE = "_", "^", "$", " "
STRESS = {"ˈ": 1, "ˌ": 2}
PUNCTUATION = ",.?!;:"
EXTRA = {"ʏ": "y"}            # short ü: the training build writes y (text_de._native_ipa does the same)
OPSET = 17
METADATA = {"model_type": "vits", "comment": "piper", "language": "German", "voice": "de", "has_espeak": "1",
            "n_speakers": "2", "sample_rate": "24000", "add_blank": "0",
            "model": "tiny-voca-de", "url": "https://github.com/marselnenaj/tiny-voca-de", "license": "Apache-2.0",
            "ai_generated_mark": "every output carries the AI-generated audio mark of tiny_voca.watermark (EU AI Act Art. 50(2))"}


def codepoints():
    """The codepoints sherpa may send, in tokens.txt order: Piper's pad, bos, eos and space first."""
    chars = [PAD, BOS_CP, EOS_CP, SPACE, *PUNCTUATION, *STRESS, "ː", "̃", "̧"]
    for phone in (*T.PHONES, *T.FALLBACK, *EXTRA):
        for char in unicodedata.normalize("NFD", phone):
            if char not in chars:
                chars.append(char)
    return chars


def tables():
    """Lookup tables over codepoint ids: single codepoint -> token, codepoint pair -> token, stress level."""
    chars = codepoints()
    k = len(chars)
    sym = T.SYMBOL_TO_ID
    single = np.full(k, -1, np.int64)
    pair = np.full((k, k), -1, np.int64)
    level = np.zeros(k, np.int64)
    phoneish = []
    for i, char in enumerate(chars):
        if char in STRESS:
            level[i] = STRESS[char]
        elif char == SPACE:
            single[i] = sym[T.SP]
        elif char in PUNCTUATION:
            single[i] = sym[char]
        elif char in (PAD, BOS_CP, EOS_CP) or unicodedata.combining(char) or char == "ː":
            pass                                    # dropped unless joined to the codepoint before
        else:
            mapped = T.canonical(EXTRA.get(char, char))
            single[i] = sym[mapped[0]] if mapped else sym[T.UNK]
            phoneish.append(i)
    joiners = [i for i, char in enumerate(chars) if unicodedata.combining(char) or char == "ː"]
    for a in phoneish:
        for b in phoneish + joiners:
            joined = unicodedata.normalize("NFC", chars[a] + chars[b])
            mapped = T.canonical(EXTRA.get(joined, joined))
            if mapped and len(mapped) == 1:
                pair[a, b] = sym[mapped[0]]
    # eSpeak NG has no IPA for the German phoneme ʊɐ and writes "??" (text_de._native_ipa maps it the same way).
    # A sentence's own question mark comes after it, so joining left to right keeps that one.
    question = chars.index("?")
    pair[question, question] = sym["ʊɐ"]
    return chars, single, pair, level


def convert_reference(ids, single, pair, level):
    """Plain-Python version of the graph (the test compares both): codepoint ids -> (tokens, stress)."""
    ids = [i for i in ids if i > 2]
    cps, stress, pending = [], [], 0
    for i in ids:
        if level[i]:
            pending = int(level[i])
            continue
        cps.append(i)
        stress.append(pending)
        pending = 0
    units, unit_stress, i = [], [], 0
    while i < len(cps):
        if i + 1 < len(cps) and pair[cps[i], cps[i + 1]] >= 0 and stress[i + 1] == 0:
            unit, step = pair[cps[i], cps[i + 1]], 2
        else:
            unit, step = single[cps[i]], 1
        if unit >= 0:
            units.append(int(unit))
            unit_stress.append(stress[i])
        i += step
    phone = set(T.PHONE_IDS)
    sp, punct = T.SYMBOL_TO_ID[T.SP], {T.SYMBOL_TO_ID[p] for p in PUNCTUATION}
    keep = [u != sp or (0 < j < len(units) - 1 and units[j - 1] in phone and units[j + 1] in phone)
            for j, u in enumerate(units)]
    units = [u for u, k in zip(units, keep) if k]
    unit_stress = [s for s, k in zip(unit_stress, keep) if k]
    keep = [not (u in punct and j and units[j - 1] == u) for j, u in enumerate(units)]
    units = [u for u, k in zip(units, keep) if k]
    unit_stress = [s for s, k in zip(unit_stress, keep) if k]
    if not units:
        units, unit_stress = [T.SYMBOL_TO_ID["."]], [0]
    bos, eos = T.SYMBOL_TO_ID[T.BOS], T.SYMBOL_TO_ID[T.EOS]
    return [bos, *units, eos], [0, *unit_stress, 0]


class Front(torch.nn.Module):
    """The conversion as a graph. Everything is vectorised; the left-to-right joining uses the parity of each run of
    joinable neighbours (in a run a b c d, a+b and c+d join)."""

    def __init__(self, single, pair, level, include_style=False):
        super().__init__()
        self.include_style = include_style
        k = len(single)
        self.k = k
        self.register_buffer("single", torch.tensor(single))
        self.register_buffer("pair", torch.tensor(pair.reshape(-1)))
        self.register_buffer("level", torch.tensor(level))
        phone = torch.zeros(len(T.SYMBOLS), dtype=torch.bool)
        phone[sorted(T.PHONE_IDS)] = True
        punct = torch.zeros(len(T.SYMBOLS), dtype=torch.bool)
        punct[[T.SYMBOL_TO_ID[p] for p in PUNCTUATION]] = True
        self.register_buffer("phone", phone)
        self.register_buffer("punct", punct)
        self.sp, self.bos, self.eos = T.SYMBOL_TO_ID[T.SP], T.SYMBOL_TO_ID[T.BOS], T.SYMBOL_TO_ID[T.EOS]
        self.dot = T.SYMBOL_TO_ID["."]

    def forward(self, input, input_lengths, scales, sid):
        c = input[0]
        c = c[(c > 2) & (c < self.k)]
        lv = self.level[c]
        before = torch.cat([torch.zeros_like(lv[:1]), lv[:-1]])
        keep = lv == 0
        c, st = c[keep], before[keep]
        nxt = torch.cat([c[1:], torch.zeros_like(c[:1])])          # 0 is the pad: never joins
        st_next = torch.cat([st[1:], torch.zeros_like(st[:1])])
        joined = self.pair[c * self.k + nxt]
        m = (joined >= 0) & (st_next == 0)
        mi = m.long()
        run = torch.cumsum(mi, 0)
        falses = torch.cumsum(1 - mi, 0)
        last = torch.cat([torch.zeros_like(run[:1]), run[~m]])[falses]
        start = m & (torch.remainder(run - last, 2) == 1)
        consumed = torch.cat([torch.zeros_like(start[:1]), start[:-1]])
        unit = torch.where(start, joined, self.single[c])
        keep = (~consumed) & (unit >= 0)
        unit, st = unit[keep], st[keep]
        ph = self.phone[unit]
        prev_ph = torch.cat([torch.zeros_like(ph[:1]), ph[:-1]])
        next_ph = torch.cat([ph[1:], torch.zeros_like(ph[:1])])
        keep = (unit != self.sp) | (prev_ph & next_ph)
        unit, st = unit[keep], st[keep]
        same = torch.cat([torch.zeros_like(unit[:1], dtype=torch.bool), unit[1:] == unit[:-1]])
        keep = ~(self.punct[unit] & same)
        unit, st = unit[keep], st[keep]
        one = torch.ones(1, dtype=torch.long)                       # not from unit: a sentence may be empty
        # Nothing left to say (a sentence of marks only): a lone "." keeps the model's input non-empty.
        n = torch.ones_like(unit).sum()
        unit, st = torch.cat([unit, one * self.dot]), torch.cat([st, one * 0])
        keep = torch.cumsum(torch.ones_like(unit), 0) <= n.clamp(min=1)
        unit, st = unit[keep], st[keep]
        tokens = torch.cat([one * self.bos, unit, one * self.eos])[None]
        stress = torch.cat([one * 0, st, one * 0])[None]
        speed = (1.0 / scales[1:2]).clamp(0.25, 4.0)
        voice = sid + 0 * input_lengths                            # keeps input_lengths an input of the graph
        if self.include_style:
            return tokens, stress, voice, speed, torch.zeros_like(speed), torch.ones_like(speed), torch.zeros_like(voice)
        return tokens, stress, voice, speed, torch.zeros_like(speed), torch.ones_like(speed)


def build(release, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    chars, single, pair, level = tables()
    with open(out_dir / "tokens.txt", "w", encoding="utf-8") as f:
        for i, char in enumerate(chars):
            f.write(f" {i}\n" if char == SPACE else f"{char} {i}\n")
    model = onnx.load(str(release))
    has_style = any(i.name == "style" for i in model.graph.input)
    front = Front(single, pair, level, include_style=has_style).eval()
    example = (torch.tensor([[1, 0] + [5 + i % 40 for i in range(20)] + [2]]), torch.tensor([23]),
               torch.tensor([0.667, 1.0, 0.8]), torch.tensor([0]))
    path = out_dir / "front.onnx"
    out_names = ["f_tokens", "f_stress", "f_voice", "f_speed", "f_pitch_shift", "f_pitch_range"]
    io_map = [("f_tokens", "tokens"), ("f_stress", "stress"), ("f_voice", "voice"), ("f_speed", "speed"),
              ("f_pitch_shift", "pitch_shift"), ("f_pitch_range", "pitch_range")]
    if has_style:
        out_names.append("f_style")
        io_map.append(("f_style", "style"))
    torch.onnx.export(front, example, str(path), input_names=["input", "input_lengths", "scales", "sid"],
                      output_names=out_names,
                      dynamic_axes={"input": {1: "codepoints"}}, opset_version=OPSET, dynamo=False)
    front_model = onnx.load(str(path))
    path.unlink()
    model = onnx.compose.add_prefix(model, "m_", rename_inputs=False, rename_outputs=False)
    front_model.ir_version = model.ir_version
    merged = onnx.compose.merge_models(
        front_model, model,
        io_map=io_map,
        outputs=["audio"])
    assert [i.name for i in merged.graph.input] == ["input", "input_lengths", "scales", "sid"], merged.graph.input
    del merged.metadata_props[:]
    for key, value in METADATA.items():
        merged.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(merged)
    onnx.save(merged, str(out_dir / "model.onnx"))
    (out_dir / "MODEL_CARD").write_text(
        "tiny-voca-de for sherpa-onnx 1.x (Piper format): model.onnx + tokens.txt, voices 0 = DE-F, 1 = DE-M.\n"
        "Needs sherpa-onnx's espeak-ng-data. Apache-2.0. https://github.com/marselnenaj/tiny-voca-de\n"
        "Every output carries the machine-readable AI-generated audio mark (tiny-voca-check).\n", encoding="utf-8")
    return out_dir / "model.onnx"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("release", type=Path, help="tiny-voca-de.onnx from the release")
    parser.add_argument("output", type=Path, help="directory for model.onnx and tokens.txt")
    args = parser.parse_args()
    if T.frontend() != "de":
        parser.error("run with TINY_VOCA_FRONTEND=de")
    print(build(args.release, args.output))


if __name__ == "__main__":
    main()
