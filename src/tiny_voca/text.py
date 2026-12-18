# Changed for tiny-voca-de: the German front end (TINY_VOCA_FRONTEND=de, the default here) and its revision 2 (spell_de, respell_de). Original: tiny-voca by n4ze3m (Apache-2.0).
"""English front end: text -> phoneme tokens with a stress feature.

The same code runs during annotation, training-set preparation and inference,
so tokens can never drift between them. Two programs can produce the phonemes:

* ``espeak`` (front-end version 3, the default): eSpeak NG, as described below.
  The current checkpoints and annotations were made with it.
* ``own`` (front-end version 4): the separate ``dizione`` package, a dictionary
  built from CMUdict, a small model for unknown words and rules. No eSpeak, so
  the whole system can be shipped under a permissive licence. Same 76 symbols.

Choose with ``set_frontend("own")`` or ``TINY_VOCA_FRONTEND=own``. Everything
below about tokens holds for both; the rest of this note is the eSpeak path.

* eSpeak NG (``en-us``) is the only pronunciation source. It is an external
  rule-based program: no neural G2P and no downloaded weights.
* A token is one eSpeak phoneme exactly as eSpeak segments it (``--sep``), for
  example ``t``, ``aɪ``, ``ɑːɹ`` or ``n̩``. This is also the label inventory of
  the phoneme recogniser used for offline forced alignment, so one aligned
  label corresponds to exactly one token.
* Lexical stress is a parallel feature (0 none, 1 primary, 2 secondary), not a
  token, so it never has to be given audio frames.
* Punctuation, word boundaries and the utterance edges are explicit tokens that
  may last zero frames. They carry pauses when the recording has them.

Versions 1 and 2 encoded IPA as UTF-8 bytes and piped text to eSpeak without a
final newline; eSpeak NG 1.51 then drops the last character of the input, so
the final phonemes of every clause were wrong. Version 3 terminates the input
and has a regression test for it.
"""

from dataclasses import dataclass
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import unicodedata

FRONTEND_VERSION = 3
ESPEAK_VOICE = "en-us"
SEPARATOR = "_"
FRONTENDS = ("espeak", "own", "de")
FRONTEND_VARIABLE = "TINY_VOCA_FRONTEND"
_frontend = os.environ.get(FRONTEND_VARIABLE, "de")   # tiny-voca-de: German by default
if _frontend not in FRONTENDS:
    raise ValueError(f"{FRONTEND_VARIABLE} must be one of {FRONTENDS}, not {_frontend!r}")
# Revisions of the German front end: 1 is the v0.1 model's (text_de.normalize_de, eSpeak as it is); 2 writes every
# number out with spell_de, respells English words and st/sp compounds (respell_de) and keeps one main stress per
# word; 3 adds 14 human paralinguistic tokens and inline style/vocalization tags (expressive_de).
DE_REVISIONS = (1, 2, 3)
DE_REVISION_VARIABLE = "TINY_VOCA_DE_REVISION"
_de_revision = int(os.environ.get(DE_REVISION_VARIABLE, "1"))
if _de_revision not in DE_REVISIONS:
    raise ValueError(f"{DE_REVISION_VARIABLE} must be one of {DE_REVISIONS}, not {_de_revision!r}")

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
CONSONANTS = ("p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
              "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ")
VOWELS = ("ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
          "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
          "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩")
PHONES = CONSONANTS + VOWELS
# Append-only: changing the order or removing a symbol invalidates checkpoints.
BASE_SYMBOLS = SPECIALS + PUNCTUATION + PHONES
PARALINGUISTICS = ()
PARALINGUISTIC_SET = frozenset()
SYMBOLS = BASE_SYMBOLS
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
PARALINGUISTIC_IDS = frozenset()
VOICELESS = frozenset(("p", "t", "k", "f", "θ", "s", "ʃ", "h", "tʃ", "ʔ"))
VOWEL_SET = frozenset(VOWELS)
STRESS_MARKS = {"ˈ": 1, "ˌ": 2}

# eSpeak phonemes outside the inventory (foreign words, rare allophones) map to
# the closest inventory phone(s). Anything else becomes <unk> and is reported.
FALLBACK = {
    "r": ("ɹ",), "ɻ": ("ɹ",), "ʁ": ("ɹ",), "x": ("k",), "ç": ("h",), "ɬ": ("l",), "ɫ": ("l",), "ɲ": ("n", "j"),
    "ts": ("t", "s"), "dz": ("d", "z"), "β": ("v",), "ɣ": ("ɡ",), "ʎ": ("l", "j"),
    "a": ("æ",), "aː": ("ɑː",), "ɑ": ("ɑː",), "ɒ": ("ɑː",), "ɑ̃": ("ɑː",), "ɔ̃": ("ɔː",), "ɛ̃": ("æ",),
    "e": ("eɪ",), "eː": ("eɪ",), "o": ("oʊ",), "u": ("uː",), "y": ("uː",), "yː": ("uː",),
    "ø": ("ɜː",), "øː": ("ɜː",), "œ": ("ɜː",), "ɜ": ("ɜː",), "ɛː": ("ɛ",), "ɪː": ("ɪ",),
    "əʊ": ("oʊ",), "eə": ("ɛɹ",), "ɪə": ("iə",), "ʊə": ("ʊɹ",), "aʊɚ": ("aʊ", "ɚ"), "l̩": ("əl",), "m̩": ("ə", "m"),
}

_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'",
                         "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
                         "–": "—", "―": "—", "[": "(", "{": "(", "]": ")", "}": ")"})
_PUNCTUATION_CHARS = frozenset(PUNCTUATION)

# German (TINY_VOCA_FRONTEND=de): a separate inventory from text_de / de_symbols.json.
# Chosen at import time only, because every module copies these tables on import.
if _frontend == "de":
    from . import text_de as _de
    from .expressive_de import PARALINGUISTICS as _DE_PARALINGUISTICS, PARALINGUISTIC_SET as _DE_PARALINGUISTIC_SET
    _inventory = _de.inventory() or {"consonants": [], "vowels": [], "voiceless": [], "fallback": {}}
    CONSONANTS, VOWELS = tuple(_inventory["consonants"]), tuple(_inventory["vowels"])
    PHONES = CONSONANTS + VOWELS
    BASE_SYMBOLS = SPECIALS + PUNCTUATION + PHONES
    PARALINGUISTICS = _DE_PARALINGUISTICS
    PARALINGUISTIC_SET = _DE_PARALINGUISTIC_SET
    SYMBOLS = BASE_SYMBOLS + PARALINGUISTICS
    SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
    PHONE_SET = frozenset(PHONES)
    PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
    PARALINGUISTIC_IDS = frozenset(SYMBOL_TO_ID[p] for p in PARALINGUISTICS)
    VOICELESS = frozenset(_inventory["voiceless"])
    VOWEL_SET = frozenset(VOWELS)
    FALLBACK = {key: tuple(value) for key, value in _inventory["fallback"].items()}
    ESPEAK_VOICE = "de"
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc"}
_LANGUAGE_TAG = re.compile(r"\((?:_?[a-z0-9]_?){2,3}(?:-(?:_?[a-z0-9]_?)+)*\)")


class NothingToPronounce(ValueError):
    """The text has no word, number or letter to say: only marks, emoji and the like."""


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple
    unknown: tuple  # eSpeak phonemes that had no inventory mapping

    def __len__(self):
        return len(self.ids)


def frontend():
    """Name of the program that produces the phonemes: ``"espeak"`` or ``"own"``."""
    return _frontend


def set_frontend(name):
    """Select the phonemizer for this process. Tokens of the two front ends
    must not be mixed: annotations and checkpoints record which one made them."""
    global _frontend
    if (name == "de") != (_frontend == "de"):
        if name == _frontend:
            return
        raise ValueError("the German front end has its own symbol table: select it with TINY_VOCA_FRONTEND=de before import")
    if name not in FRONTENDS:
        raise ValueError(f"front end must be one of {FRONTENDS}, not {name!r}")
    _frontend = name


def _dizione():
    try:
        import dizione
    except ImportError as error:
        raise RuntimeError('the "own" front end needs the dizione package: pip install dizione') from error
    if tuple(dizione.symbols.SYMBOLS) != SYMBOLS:
        raise RuntimeError("dizione's symbol inventory differs from this model's")
    return dizione


def de_revision():
    """The revision of the German front end in use (1 or 2)."""
    return _de_revision


def set_de_revision(revision):
    """Select the German front end's revision. Unlike the front end itself this can change inside a process: both
    revisions share the German symbol table."""
    global _de_revision
    if revision not in DE_REVISIONS:
        raise ValueError(f"German front end revision must be one of {DE_REVISIONS}, not {revision!r}")
    _de_revision = revision


def frontend_identity():
    if _frontend == "de" and _de_revision in (2, 3):
        from . import respell_de, spell_de
        tables = json.dumps([respell_de.SECOND_PARTS, sorted(respell_de.NOT_COMPOUNDS), respell_de.NOT_INSIDE, respell_de.DENGLISCH,
                             sorted(respell_de._PHRASE_ONLY), sorted(respell_de._GERMAN_WORDS), respell_de._ENDINGS,
                             spell_de.ABBREVIATIONS, spell_de.CODES, respell_de.INTERJECTIONS], sort_keys=True, ensure_ascii=False)
        if _de_revision == 3:
            from . import expressive_de
            return {"frontend_version": "de-3", "phonemizer": _de.ESPEAK_BUILD, "flags": _de.ESPEAK_FLAGS,
                    "normalizer": "spell_de", "normalizer_version": spell_de.VERSION, "respell_version": respell_de.VERSION,
                    "expressive_version": expressive_de.VERSION,
                    "tables": hashlib.sha256(tables.encode()).hexdigest(), "one_main_stress": True,
                    "voice": "de", "separator": SEPARATOR,
                    "symbols": list(SYMBOLS), "paralinguistics": list(PARALINGUISTICS),
                    "fallback": {key: list(value) for key, value in sorted(FALLBACK.items())}}
        return {"frontend_version": "de-2", "phonemizer": _de.ESPEAK_BUILD, "flags": _de.ESPEAK_FLAGS,
                "normalizer": "spell_de", "normalizer_version": spell_de.VERSION, "respell_version": respell_de.VERSION,
                "tables": hashlib.sha256(tables.encode()).hexdigest(), "one_main_stress": True,
                "voice": "de", "separator": SEPARATOR,
                "symbols": list(BASE_SYMBOLS), "fallback": {key: list(value) for key, value in sorted(FALLBACK.items())}}
    if _frontend == "de":
        return {"frontend_version": "de-1", "phonemizer": _de.ESPEAK_BUILD, "flags": _de.ESPEAK_FLAGS,
                "normalizer_version": _de.NORMALIZER_VERSION, "voice": "de", "separator": SEPARATOR,
                "symbols": list(BASE_SYMBOLS), "fallback": {key: list(value) for key, value in sorted(FALLBACK.items())}}
    if _frontend == "own":
        phonemizer = _dizione()
        return {"frontend_version": phonemizer.VERSION, "phonemizer": "dizione", "symbols": list(SYMBOLS)}
    return {"frontend_version": FRONTEND_VERSION, "voice": ESPEAK_VOICE, "separator": SEPARATOR,
            "symbols": list(SYMBOLS), "fallback": {key: list(value) for key, value in sorted(FALLBACK.items())}}


def frontend_runtime():
    """What an annotation run records about the exact program behind its
    tokens: the eSpeak version, or the fingerprint of the phonemizer build."""
    if _frontend == "own":
        return {"phonemizer": _dizione().identity()["fingerprint"]}
    if _frontend == "de":
        return {"espeak_version": _de.espeak_version()}
    return {"espeak_version": espeak_version()}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"-{2,}|\s-\s", "—", text)
    return re.sub(r"\s+", " ", text).strip()


def chunks(text):
    """Yield ``(is_punctuation, piece)``. Decimals, clock times, digit groups,
    contractions, title abbreviations and initialisms stay inside the text piece
    for eSpeak; every other punctuation mark becomes its own token."""
    start = 0
    for i, char in enumerate(text):
        if char not in _PUNCTUATION_CHARS:
            continue
        previous = text[i-1] if i else ""
        following = text[i+1] if i+1 < len(text) else ""
        if char == "'" and previous.isalnum() and following.isalnum():
            continue
        if char in ".,:" and previous.isdigit() and following.isdigit():
            continue
        if char == ".":
            word = re.search(r"([A-Za-z]+)$", text[:i])
            if word and word[1].lower() in ABBREVIATIONS:
                continue
            if previous.isalpha() and following.isalpha():
                continue
        if text[start:i].strip():
            yield False, text[start:i].strip()
        yield True, char
        start = i+1
    if text[start:].strip():
        yield False, text[start:].strip()


def espeak_executable():
    executable = shutil.which("espeak-ng")
    if executable is None:
        raise RuntimeError("Install espeak-ng on the cloud machine before preprocessing/inference")
    return executable


def espeak_version():
    return subprocess.run([espeak_executable(), "--version"], capture_output=True, text=True, check=True, timeout=10).stdout.strip()


def espeak_words(piece):
    """Phonemize one text piece. Returns words as lists of ``(phone, stress)``.

    The input must end with a newline: eSpeak NG 1.51 silently drops the last
    character of unterminated standard input.
    """
    if _frontend == "de":
        return parse_espeak(_de.espeak_ipa(piece))
    result = subprocess.run(
        [espeak_executable(), "-q", "--ipa", "--sep=" + SEPARATOR, "-v", ESPEAK_VOICE, "--stdin"],
        input=piece.rstrip("\n") + "\n", text=True, capture_output=True, check=True, timeout=30)
    return parse_espeak(result.stdout)


def parse_espeak(output):
    words = []
    for word in _LANGUAGE_TAG.sub("", output).split():
        units = []
        for unit in word.split(SEPARATOR):
            stress = 0
            for mark, level in STRESS_MARKS.items():
                if mark in unit:
                    stress = stress or level
                    unit = unit.replace(mark, "")
            unit = "".join(c for c in unit if unicodedata.category(c) != "Cf" and c not in "()")
            if unit:
                units.append((unit, stress))
        if units:
            words.append(units)
    return words


@functools.lru_cache(maxsize=65536)
def _word_ipa(word):
    return _de.espeak_ipa(word)


def one_main_stress(words):
    """Every main stress of a word after its first becomes a secondary one (German front end revision 2).

    eSpeak gives each part of a hyphenated word ("Bahn-steig", "Kick-off") a main stress of its own; in a German
    compound only the first part carries it."""
    out = []
    for word in words:
        seen = False
        units = []
        for phone, level in word:
            if level == 1 and seen:
                level = 2
            seen = seen or level == 1
            units.append((phone, level))
        out.append(units)
    return out


def canonical(phone):
    """Map an eSpeak phoneme to inventory phones; ``None`` when unknown."""
    if phone in PHONE_SET:
        return (phone,)
    if phone in FALLBACK:
        return FALLBACK[phone]
    stripped = "".join(c for c in unicodedata.normalize("NFD", phone) if not unicodedata.combining(c))
    for candidate in (stripped, stripped.replace("ː", ""), stripped + "ː"):
        if candidate != phone and candidate in PHONE_SET:
            return (candidate,)
        if candidate != phone and candidate in FALLBACK:
            return FALLBACK[candidate]
    return None


def tokenize(pieces):
    """Build the token sequence from ``(kind, value)`` pieces where ``kind`` is
    ``True`` (punctuation), ``"para"`` (paralinguistic vocalization token) or
    ``False`` (parsed eSpeak word list). Pure function (testable without eSpeak)."""
    symbols, stress, unknown = [BOS], [0], []
    for kind, value in pieces:
        if kind == "para":
            symbols.append(value)
            stress.append(0)
            continue
        if kind:
            if symbols[-1] != value:  # collapse repeats such as "!!"
                symbols.append(value)
                stress.append(0)
            continue
        for word in value:
            if symbols[-1] in PHONE_SET or symbols[-1] == UNK:
                symbols.append(SP)
                stress.append(0)
            for phone, level in word:
                mapped = canonical(phone)
                if mapped is None:
                    unknown.append(phone)
                    mapped = (UNK,)
                # A fallback may expand to several phones: stress goes to its first vowel.
                carrier = next((i for i, item in enumerate(mapped) if item in VOWEL_SET), 0)
                for index, item in enumerate(mapped):
                    symbols.append(item)
                    stress.append(level if index == carrier else 0)
    symbols.append(EOS)
    stress.append(0)
    if not any(s in PHONE_SET or s == UNK or s in PARALINGUISTIC_SET for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(stress), tuple(unknown))


def _phonemize_de_v2_pieces(text):
    """German revision 2 text span -> list of ``(is_punctuation, value)`` pieces."""
    from .respell_de import respell
    from .spell_de import spell_de
    given = []
    text = respell(spell_de(normalize_text(text)), _word_ipa)
    if _de_revision == 3:
        from .expressive_de import fix_german_pronunciation
        text = fix_german_pronunciation(text)
    text = re.sub(r"\]\]-(?=[^\W\d_])", "]]\ue002", re.sub(r"(?<=[^\W\d_])-\[\[", "\ue002[[", text))
    text = re.sub(r"\[\[([^\]]*)\]\]", lambda m: given.append(m[1]) or f" \ue000{len(given) - 1}\ue001 ", text)
    parts = list(chunks(normalize_text(text)))
    segments = [[(seg.startswith("\ue000"), seg.strip()) for seg in re.split(r"(\ue000\d+\ue001)", piece) if seg.strip()]
                for punctuation, piece in parts if not punctuation]
    ipas = iter(_de.espeak_ipa_many([seg.strip("\ue002 ") for piece in segments for placeholder, seg in piece
                                     if not placeholder]))

    def joined(piece):
        out = ""
        for i, (placeholder, seg) in enumerate(piece):
            ipa = given[int(seg[1:-1])] if placeholder else next(ipas)
            glue = seg.startswith("\ue002") or i > 0 and piece[i - 1][1].endswith("\ue002")
            out += ("_" if glue else " ") + ipa if out else ipa
        return out
    said = iter([joined(piece) for piece in segments])
    return [(True, piece) if punctuation else (False, one_main_stress(parse_espeak(next(said))))
            for punctuation, piece in parts]


def phonemize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    if _frontend == "own":
        return tokenize(_dizione().pieces(text))
    pieces = []
    if _frontend == "de" and _de_revision == 3:
        from .expressive_de import extract_paralinguistic_placeholders, extract_style
        _, cleaned = extract_style(text)
        marked, paras = extract_paralinguistic_placeholders(cleaned)
        if not paras:
            if not marked.strip():
                raise NothingToPronounce("the text has nothing to pronounce")
            return tokenize(_phonemize_de_v2_pieces(marked))
        for seg in re.split(r"(\ue003\d+\ue004)", marked):
            if not seg or not seg.strip():
                continue
            if seg.startswith("\ue003") and seg.endswith("\ue004"):
                pieces.append(("para", paras[int(seg[1:-1])]))
            else:
                pieces.extend(_phonemize_de_v2_pieces(seg))
        return tokenize(pieces)
    if _frontend == "de" and _de_revision == 2:
        return tokenize(_phonemize_de_v2_pieces(text))
    if _frontend == "de":
        text = _de.normalize_de(normalize_text(text))
        parts = list(chunks(normalize_text(text)))
        ipas = iter(_de.espeak_ipa_many([piece for punctuation, piece in parts if not punctuation]))
        return tokenize([(True, piece) if punctuation else (False, parse_espeak(next(ipas))) for punctuation, piece in parts])
    for punctuation, piece in chunks(normalize_text(text)):
        pieces.append((True, piece) if punctuation else (False, espeak_words(piece)))
    return tokenize(pieces)


def is_phone(token_ids):
    """Boolean list/tensor helper: tokens that must be realised as audio."""
    return [int(i) in PHONE_IDS for i in token_ids]
