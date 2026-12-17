"""Build the frozen German symbol inventory (src/tiny_voca/de_symbols.json) from
the training texts: every eSpeak unit seen at least --min-count times becomes a
symbol; rarer units are mapped to the closest kept symbol (FALLBACK) or left as
unknown (those rows are rejected by annotation).

    TINY_VOCA_FRONTEND=de python tools/de_inventory.py --texts texts.txt
"""

import argparse
from collections import Counter
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import unicodedata

os.environ["TINY_VOCA_FRONTEND"] = "de"
from tiny_voca import text as T  # noqa: E402
from tiny_voca import text_de  # noqa: E402

VOWEL_LETTERS = set("aeiouyæøœɐɑɒɔəɘɛɜɞɤɨɪɯɵɶʉʊʌʏ")
VOICELESS_DE = {"p", "t", "k", "f", "s", "ʃ", "ç", "x", "h", "ts", "pf", "tʃ", "ʔ", "θ", "χ"}
# Hand choices for rare / foreign units (checked against the corpus counts).
MANUAL_FALLBACK = {
    "ʁ": ("ɾ",), "χ": ("x",), "ɑ̃": ("a",), "ɛ̃": ("ɛ",), "ɔ̃": ("ɔ",), "œ̃": ("œ",), "θ": ("s",), "ð": ("d",),
    "w": ("v",), "ɹ": ("ɾ",), "ɒ": ("ɔ",), "ʌ": ("a",), "æ": ("ɛ",), "dʒ": ("d", "ʃ"), "ɲ": ("n", "j"),
    "ɪː": ("iː",), "ʊː": ("uː",), "əʊ": ("oː",), "eɪ": ("eː",), "ɜː": ("øː",), "oʊ": ("oː",), "ɔɪ": ("ɔø",),
    "ɑ": ("a",), "ʏ": ("y",), "ɐ": ("ɜ",), "tʃ": ("t", "ʃ"), "ʒ": ("ʃ",), "əl": ("ə", "l"), "ɛɪ": ("ɛ", "ɪ"),
    "eə": ("ɛ", "ɜ"), "ɔː": ("ɔ",), "iə": ("iː", "ə"), "aɪə": ("aɪ", "ə"), "ʊə": ("uː", "ə"), "aː": ("ɑː",),
}
# Aligner (wav2vec2-lv-60-espeak-cv-ft) labels for inventory phones it lacks.
ALIGNER_CANDIDATES = {"ʊɐ": "ʊə", "ʏ": "y", "ɐ": "ɐ", "ɜ": "ɜ", "øː": "øː", "ɔø": "ɔø", "pf": "pf", "ɾ": "ɾ"}


def units(text):
    found = []
    for punctuation, piece in T.chunks(T.normalize_text(text_de.normalize_de(T.normalize_text(text)))):
        if punctuation:
            continue
        for word in T.parse_espeak(text_de.espeak_ipa(piece)):
            found.extend(unit for unit, _ in word)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts", type=Path, required=True, help="One training text per line")
    parser.add_argument("--min-count", type=int, default=30)
    parser.add_argument("--aligner-vocab", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    texts = [line.strip() for line in args.texts.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for index, found in enumerate(pool.map(units, texts, chunksize=16), 1):
            counts.update(found)
            if index % 2000 == 0:
                print(index, "of", len(texts), file=sys.stderr, flush=True)
    kept = sorted(u for u, n in counts.items() if n >= args.min_count and u not in MANUAL_FALLBACK)
    vowels = [u for u in kept if unicodedata.normalize("NFD", u)[0] in VOWEL_LETTERS]
    consonants = [u for u in kept if u not in vowels]
    fallback = {}
    for unit, _count in counts.items():
        if unit in kept:
            continue
        target = MANUAL_FALLBACK.get(unit)
        if target and all(t in kept for t in target):
            fallback[unit] = list(target)
    vocabulary = json.loads(args.aligner_vocab.read_text(encoding="utf-8"))
    aligner_fallback = {}
    for phone in kept:
        if phone in vocabulary:
            continue
        stripped = "".join(c for c in unicodedata.normalize("NFD", phone) if not unicodedata.combining(c))
        for candidate in (ALIGNER_CANDIDATES.get(phone), stripped, stripped.replace("ː", ""), stripped + "ː"):
            if candidate and candidate in vocabulary:
                aligner_fallback[phone] = candidate
                break
        else:
            raise SystemExit(f"no aligner label for {phone!r}; add one to ALIGNER_CANDIDATES")
    result = {"note": "German eSpeak NG inventory for tiny-voca; append-only once a checkpoint exists",
              "espeak": text_de.ESPEAK_BUILD, "flags": text_de.ESPEAK_FLAGS,
              "consonants": consonants, "vowels": vowels,
              "voiceless": sorted(u for u in consonants if u in VOICELESS_DE),
              "fallback": dict(sorted(fallback.items())), "aligner_fallback": aligner_fallback,
              "counts": dict(counts.most_common())}
    text_de.INVENTORY_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("consonants", "vowels", "voiceless", "fallback", "aligner_fallback")}, ensure_ascii=False))
    unknown = {u: n for u, n in counts.items() if u not in kept and u not in fallback}
    print("unmapped (rows rejected):", unknown)


if __name__ == "__main__":
    main()
