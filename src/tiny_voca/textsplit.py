"""Text into the pieces the model reads: sentences, a full stop at the end, shorter pieces for long sentences, and the
``Chunker`` for text that arrives piece by piece. Plain Python without torch, so that light servers (ONNX Runtime,
``tiny_voca.wyoming_server``) can use it."""
import re

from .text import frontend

_SPACE = re.compile("[\\s" + chr(0xFEFF) + "]+")    # JavaScript's \s, which the demo uses, takes U+FEFF too
_SENTENCE_END = re.compile(r"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]“»]))\s+(?=["'(\[„»]?[A-ZÄÖÜ0-9])""")
_NOT_AN_END = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
                         re.IGNORECASE | re.ASCII)
# German: abbreviations, and a number with a full stop is an ordinal ("am 3. Mai", "im 2. Stock").
_NOT_AN_END_DE = re.compile(r"(?:(?:^|(?<=[\s(]))(?:ca|bzw|usw|vgl|ggf|evtl|inkl|exkl|zzgl|bspw|sog|nr|str|tel|abs|hr|fr|dr|prof|st|mio|mrd|jh|"
                            r"jan|feb|mär|apr|jun|jul|aug|sep|sept|okt|nov|dez|[a-zäöü])|\d)\.$", re.IGNORECASE)
_CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")
_TEXT_END = re.compile("[\\s" + chr(0xFEFF) + "]+$")
_CLOSING = "\"'”’)]»"                               # these may stand after the last mark: She said "go!"
# German: a short answer that is complete in itself, then a comma and a new main clause ("Mach ich, ich vergrößere
# die Überschrift."). The voice reads a comma as "more is coming" and lets the pitch rise; the answer is read as a
# sentence of its own instead, unless the next word ties the two together ("Mach ich, sobald du willst.").
_ANSWERS_DE = (r"(?i)^((?:mach(?:e)? ich|machen wir|wird gemacht|geht klar|alles klar|kein problem|erledigt|verstanden|"
               r"passt|stimmt|fertig|gerne?)),")
_REPLY_DE = re.compile(_ANSWERS_DE + r"\s+(?=(\w+)\W)")
_REPLY_OPEN_DE = re.compile(_ANSWERS_DE + r"\s*\w*$")          # the word after the comma is still arriving
_JOINING_DE = frozenset("und oder aber sondern denn doch wenn sobald falls dass weil ob wie als bevor nachdem solange "
                        "sofern obwohl damit bis wo was nur sowie".split())


def _reply(text):
    """German: ``(answer, rest)`` when ``text`` starts with a complete short answer and a comma that ends it, else
    ``None``; ``"wait"`` when the word after the comma has not arrived yet (``Chunker``)."""
    if frontend() != "de":
        return None
    found = _REPLY_DE.match(text)
    if found is None:
        return "wait" if _REPLY_OPEN_DE.match(text) else None
    if found[2].lower() in _JOINING_DE:
        return None
    return found[1] + ".", text[found.end():]


def _replies(part):
    split = _reply(part)
    return [split[0], split[1]] if isinstance(split, tuple) and split[1].strip() else [part]


def sentences(text):
    """The sentences of ``text``, without a break after a title or an initial
    or inside a number; for German also not after an abbreviation or an
    ordinal number ("am 3. Mai"), and a short answer before a comma as a sentence of its own ("Mach ich.")."""
    not_an_end = _NOT_AN_END_DE if frontend() == "de" else _NOT_AN_END
    parts, current = [], ""
    for piece in _SENTENCE_END.split(_SPACE.sub(" ", text).strip()):
        current = f"{current} {piece}" if current else piece
        if not not_an_end.search(current):
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return [piece for part in parts if any(char.isalnum() for char in part) for piece in _replies(part)]


def finished(text):
    """``text`` with a full stop added when it ends without a mark. Before a
    final mark the voice lengthens the last syllable and lets the sound fall;
    without one the audio breaks off. A face or another sign after the last
    word is no mark ("see you :)"), a comma or a colon is one."""
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    last = _SPACE.split(body)[-1]
    if any(char.isalnum() for char in last):
        marked = last.rstrip(_CLOSING)[-1:] in tuple(".!?…,;:")
    else:
        marked = any(char in ".!?…" for char in last) or last in (",", ";", ":")
    return text if marked else body + "."


def shorter(text):
    """``text`` in smaller pieces: cut after commas and the like if it has
    any, else in two between words. ``[]`` for a single word."""
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


class Chunker:
    """Text in as it arrives, pieces to speak out as soon as they are complete.

    A sentence is complete when the next one has started (the same rule as ``infer.sentences``: a mark, a space
    and a capital, not after an abbreviation or an ordinal). With ``first_clause`` the first clause of the text
    comes out on its own as soon as a comma, semicolon, colon or dash and a space follow it.
    """

    def __init__(self, first_clause=True):
        self.first_clause = first_clause
        self.buffer = ""
        self.started = False

    def feed(self, text):
        self.buffer = _SPACE.sub(" ", self.buffer + text).lstrip()
        out = []
        if self.first_clause and not self.started:
            end = _CLAUSE_END.search(self.buffer)
            sentence = _SENTENCE_END.search(self.buffer)
            reply = _reply(self.buffer)
            if reply == "wait":
                return out                                  # the next word decides: "Mach ich." or "Mach ich, sobald"
            if isinstance(reply, tuple):
                out.append(reply[0])
                self.started = True
                self.buffer = reply[1]
            elif end and (sentence is None or end.start() < sentence.start()):
                clause = self.buffer[:end.start()]
                if any(char.isalnum() for char in clause):
                    out.append(clause)
                    self.started = True
                self.buffer = self.buffer[end.end():]
        not_an_end = _NOT_AN_END_DE if frontend() == "de" else _NOT_AN_END
        start = 0
        for boundary in _SENTENCE_END.finditer(self.buffer):
            piece = self.buffer[start:boundary.start()]
            if not_an_end.search(piece):
                continue
            if any(char.isalnum() for char in piece):
                out += _replies(piece)
                self.started = True
            start = boundary.end()
        self.buffer = self.buffer[start:]
        return out

    def close(self):
        """The rest of the text, with a full stop when it ends without a mark."""
        rest, self.buffer = self.buffer.strip(), ""
        if not rest:
            return []
        out = sentences(finished(rest))
        self.started = self.started or bool(out)
        return out
