"""German front end (``TINY_VOCA_FRONTEND=de``): text -> eSpeak NG IPA phonemes.

Two ways to run eSpeak NG, chosen with ``TINY_VOCA_ESPEAK`` (``native`` or ``wasm``):

- ``native`` (the default when the ``espeakng-loader`` package is installed): the eSpeak NG 1.52.0 library
  in-process, about 0.05 ms per text piece. Once short ü (``ʏ``, which the training build writes as ``y``) is
  mapped, its output equals the training build's for 98.6 % of the pieces of the training text; the rest are
  small stress and dictionary differences of the newer version.
- ``wasm``: the build the model was trained on, the eSpeak NG WebAssembly build in npm ``espeak-ng`` 1.0.2
  (eSpeak NG 1.52-dev; ``npm install`` in the repository root), run through ``tools/espeak-de.mjs`` with exactly
  these flags, about 20 ms per piece:

    --phonout out --sep=_ -q -b 1 --ipa -v de -f in.txt

``normalize_de``
is deliberately small and table-driven so it can be ported line by line to
TypeScript: abbreviations, ordinals before month names, units and symbols.
Everything else (cardinal numbers, decimals, years) is left to eSpeak.

The symbol inventory is frozen in ``de_symbols.json`` (generated once from the
training corpus by ``tools/de_inventory.py``); it is append-only like the
English one.
"""

import atexit
from collections import deque
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading

HERE = Path(__file__).resolve().parent
NODE_SCRIPT = Path(os.environ.get("TINY_VOCA_DE_PHONEMIZER", HERE.parent.parent / "tools" / "espeak-de.mjs"))
INVENTORY_FILE = HERE / "de_symbols.json"
ESPEAK_FLAGS = ["--phonout", "out", "--sep=_", "-q", "-b", "1", "--ipa", "-v", "de", "-f", "in.txt"]
ESPEAK_BUILD = "espeak-ng npm 1.0.2 (eSpeak NG 1.52-dev, WebAssembly)"
NORMALIZER_VERSION = 1
BACKEND_VARIABLE = "TINY_VOCA_ESPEAK"


def inventory():
    if not INVENTORY_FILE.exists():
        return None
    data = json.loads(INVENTORY_FILE.read_text(encoding="utf-8"))
    return data


# --- numbers --------------------------------------------------------------

_ONES = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn",
         "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
_TENS = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"]


def cardinal(n):
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        ones, tens = n % 10, n // 10
        return (("ein" if ones == 1 else _ONES[ones]) + "und" if ones else "") + _TENS[tens]
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return ("ein" if hundreds == 1 else _ONES[hundreds]) + "hundert" + (cardinal(rest) if rest else "")
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        return ("ein" if thousands == 1 else cardinal(thousands)) + "tausend" + (cardinal(rest) if rest else "")
    return str(n)  # eSpeak reads larger numbers itself


def ordinal(n, ending="ten"):
    """Dative/accusative ordinal (``am vierundzwanzigsten``). ``ending`` is the
    suffix for numbers below 20; 20 and up take ``s`` in front of it."""
    words = cardinal(n)
    irregular = {"eins": "ers", "drei": "drit", "sieben": "sieb", "acht": "ach"}
    for tail, stem in irregular.items():
        if n % 100 < 20 and words.endswith(tail):
            return words[: -len(tail)] + stem + ending
    if n % 100 < 20 and n % 100 != 0:
        return words + ending
    return words + "s" + ending


MONTHS = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
          "November", "Dezember", "Jan", "Feb", "Mär", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Okt", "Nov", "Dez")
MONTH_NAMES = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
               "November", "Dezember")

# Longest first. Applied on word boundaries, case-sensitive.
ABBREVIATIONS = [
    ("z. B.", "zum Beispiel"), ("z.B.", "zum Beispiel"), ("d. h.", "das heißt"), ("d.h.", "das heißt"),
    ("u. a.", "unter anderem"), ("u.a.", "unter anderem"), ("v. a.", "vor allem"), ("v.a.", "vor allem"),
    ("o. Ä.", "oder Ähnliches"), ("o.Ä.", "oder Ähnliches"), ("u. U.", "unter Umständen"), ("u.U.", "unter Umständen"),
    ("bzw.", "beziehungsweise"), ("usw.", "und so weiter"), ("etc.", "et cetera"), ("ca.", "circa"),
    ("evtl.", "eventuell"), ("ggf.", "gegebenenfalls"), ("inkl.", "inklusive"), ("exkl.", "exklusive"),
    ("zzgl.", "zuzüglich"), ("vgl.", "vergleiche"), ("Nr.", "Nummer"), ("Str.", "Straße"), ("Tel.", "Telefon"),
    ("Dr.", "Doktor"), ("Prof.", "Professor"), ("Hr.", "Herr"), ("Fr.", "Frau"), ("St.", "Sankt"),
    ("Mio.", "Millionen"), ("Mrd.", "Milliarden"), ("Tsd.", "Tausend"), ("max.", "maximal"), ("min.", "minimal"),
    ("bspw.", "beispielsweise"), ("sog.", "sogenannte"), ("u.", "und"),
]
UNITS = {"km": "Kilometer", "m": "Meter", "cm": "Zentimeter", "mm": "Millimeter", "kg": "Kilogramm", "g": "Gramm",
         "l": "Liter", "ml": "Milliliter", "h": "Stunden", "min": "Minuten", "s": "Sekunden", "ms": "Millisekunden",
         "px": "Pixel", "pt": "Punkt", "MB": "Megabyte", "GB": "Gigabyte", "KB": "Kilobyte", "TB": "Terabyte",
         "kHz": "Kilohertz", "Hz": "Hertz", "km/h": "Kilometer pro Stunde"}
SYMBOLS = {"%": " Prozent", "€": " Euro", "$": " Dollar", "£": " Pfund", "°C": " Grad Celsius", "°": " Grad",
           "&": " und ", "+": " plus ", "§": " Paragraf ", "#": " Nummer ", "@": " at "}

_ORDINAL_DATE = re.compile(r"\b(\d{1,2})\.\s?(" + "|".join(MONTHS) + r")\b\.?")
_NUMERIC_DATE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})?\b")
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})(\s?Uhr)?\b")
_UNIT = re.compile(r"(\d)\s?(" + "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True)) + r")(?![\wÄÖÜäöüß])")
_DIGIT_GROUP = re.compile(r"\b(\d{1,3}(?:\.\d{3})+)\b")


def normalize_de(text):
    for short, long in ABBREVIATIONS:
        text = re.sub(r"(?<![\wÄÖÜäöüß])" + re.escape(short) + r"(?![\wÄÖÜäöüß])", long, text)
    text = _ORDINAL_DATE.sub(lambda m: ordinal(int(m[1])) + " " + _month(m[2]), text)

    def numeric_date(m):
        day, month = int(m[1]), int(m[2])
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return m[0]
        year = (" " + m[3]) if m[3] else ""
        return f"{ordinal(day)} {MONTH_NAMES[month - 1]}{year}"
    text = _NUMERIC_DATE.sub(numeric_date, text)

    def clock(m):
        hours, minutes = int(m[1]), int(m[2])
        if hours > 24 or minutes > 59:
            return m[0]
        return f"{cardinal(hours)} Uhr" + (f" {cardinal(minutes)}" if minutes else "")
    text = _TIME.sub(clock, text)
    text = _DIGIT_GROUP.sub(lambda m: m[1].replace(".", ""), text)
    text = _UNIT.sub(lambda m: m[1] + " " + UNITS[m[2]], text)
    for symbol, word in SYMBOLS.items():
        text = text.replace(symbol, word)
    return re.sub(r"\s+", " ", text).strip()


def _month(name):
    for full in MONTH_NAMES:
        if full.startswith(name):
            return full
    return name


# --- eSpeak via Node ------------------------------------------------------

# The eSpeak NG wasm build misbehaves after a few hundred runs in one Node process (a stack overflow, then empty
# output), so a worker is replaced well before that, and an empty answer for text with letters is retried once
# in a fresh process.
RESTART_AFTER_RUNS = 150
WORKER_READ_TIMEOUT = float(os.environ.get("TINY_VOCA_NODE_TIMEOUT", "30"))

_workers_lock = threading.Lock()
_active_workers = set()


def _close_all_workers():
    with _workers_lock:
        workers = list(_active_workers)
    for worker in workers:
        try:
            worker.close()
        except Exception:
            pass


atexit.register(_close_all_workers)


class _Worker:
    def __init__(self, command=None, timeout=None):
        cmd = command if command is not None else ["node", str(NODE_SCRIPT)]
        self.timeout = WORKER_READ_TIMEOUT if timeout is None else float(timeout)
        self._stdout_queue = queue.Queue()
        self._stderr_tail = deque(maxlen=50)
        self._closed = False
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        with _workers_lock:
            _active_workers.add(self)
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self):
        try:
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self._stdout_queue.put(line)
        except Exception:
            pass
        finally:
            self._stdout_queue.put(None)

    def _drain_stderr(self):
        try:
            assert self.process.stderr is not None
            for line in self.process.stderr:
                self._stderr_tail.append(line.rstrip())
        except Exception:
            pass

    def _stderr_summary(self):
        lines = [line for line in list(self._stderr_tail) if line]
        return "; ".join(lines[-5:]) if lines else ""

    def ask(self, request):
        try:
            assert self.process.stdin is not None
            self.process.stdin.write(json.dumps({"id": 0, **request}, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
        except OSError as error:
            detail = self._stderr_summary()
            self.close()
            suffix = f" (stderr: {detail})" if detail else ""
            raise RuntimeError(f"failed writing to the eSpeak NG Node phonemizer{suffix}") from error
        try:
            line = self._stdout_queue.get(timeout=self.timeout)
        except queue.Empty as error:
            detail = self._stderr_summary()
            self.close()
            suffix = f" (stderr: {detail})" if detail else ""
            raise TimeoutError(
                f"the eSpeak NG Node phonemizer timed out after {self.timeout:.1f}s{suffix}"
            ) from error
        if not line:
            detail = self._stderr_summary()
            self.close()
            suffix = f" (stderr: {detail})" if detail else ""
            raise RuntimeError(f"the eSpeak NG Node phonemizer exited{suffix}")
        reply = json.loads(line)
        if reply.get("runs", 0) >= RESTART_AFTER_RUNS:
            self.close()
        return reply

    def close(self):
        if self._closed:
            return
        self._closed = True
        with _workers_lock:
            _active_workers.discard(self)
        try:
            if self.process.stdin is not None and not self.process.stdin.closed:
                self.process.stdin.close()
        except OSError:
            pass
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2)
        for pipe in (self.process.stdout, self.process.stderr):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except OSError:
                    pass


_local = threading.local()


def _worker(fresh=False):
    worker = getattr(_local, "worker", None)
    if fresh and worker is not None:
        worker.close()
    if fresh or worker is None or worker._closed or worker.process.poll() is not None:
        worker = _local.worker = _Worker()
    return worker


def _lost(pieces, ipas):
    return any(not ipa.strip() and re.search(r"\w", piece) for piece, ipa in zip(pieces, ipas))


# --- eSpeak as a native library ----------------------------------------------

_native_library = None
_native_lock = threading.Lock()
_CHARS_UTF8, _OUTPUT_SYNCHRONOUS, _PHONEMES_IPA = 1, 0x02, 0x02


def backend():
    """``"native"`` or ``"wasm"``: ``TINY_VOCA_ESPEAK`` if set, else native when espeakng-loader is installed."""
    chosen = os.environ.get(BACKEND_VARIABLE)
    if chosen:
        if chosen not in ("native", "wasm"):
            raise ValueError(f"{BACKEND_VARIABLE} must be native or wasm, not {chosen!r}")
        return chosen
    return "native" if importlib.util.find_spec("espeakng_loader") else "wasm"


def _native():
    global _native_library
    if _native_library is None:
        try:
            import espeakng_loader
        except ImportError as error:
            raise RuntimeError("the native eSpeak NG needs the espeakng-loader package: pip install espeakng-loader") from error
        library = ctypes.CDLL(espeakng_loader.get_library_path())
        library.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        library.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        library.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        library.espeak_TextToPhonemes.restype = ctypes.c_char_p
        library.espeak_Info.argtypes = [ctypes.c_void_p]
        library.espeak_Info.restype = ctypes.c_char_p
        if library.espeak_Initialize(_OUTPUT_SYNCHRONOUS, 0, espeakng_loader.get_data_path().encode(), 0) <= 0:
            raise RuntimeError("eSpeak NG could not be initialised")
        if library.espeak_SetVoiceByName(b"de") != 0:
            raise RuntimeError("eSpeak NG has no German voice")
        _native_library = library
    return _native_library


def _native_ipa(piece):
    """The training build's output for ``piece``: clauses joined by a space, short ü written as y."""
    with _native_lock:
        library = _native()
        text = ctypes.c_char_p(piece.strip().encode("utf-8"))
        pointer, clauses = ctypes.pointer(text), []
        while text.value:
            clause = library.espeak_TextToPhonemes(pointer, _CHARS_UTF8, _PHONEMES_IPA | (ord("_") << 8))
            if clause:
                clauses.append(clause.decode("utf-8").strip())
    return " ".join(c for c in clauses if c).replace("??", "ʊɐ").replace("ʏ", "y")


def espeak_ipa(piece):
    """IPA with ``_`` between phonemes and spaces between words, for one text piece."""
    if backend() == "native":
        return _native_ipa(piece)
    piece = piece.rstrip("\n") + "\n"
    ipa = _worker().ask({"text": piece})["ipa"]
    if _lost([piece], [ipa]):
        ipa = _worker(fresh=True).ask({"text": piece})["ipa"]
    return ipa


def espeak_ipa_many(pieces):
    """``espeak_ipa`` for several pieces in one eSpeak run (same output, one start-up instead of one per piece)."""
    pieces = [piece.strip("\n") for piece in pieces]
    if not pieces:
        return []
    if backend() == "native":
        return [_native_ipa(piece) for piece in pieces]
    ipas = _worker().ask({"pieces": pieces})["ipas"]
    if _lost(pieces, ipas):
        ipas = _worker(fresh=True).ask({"pieces": pieces})["ipas"]
    return ipas


def espeak_version():
    if backend() == "native":
        with _native_lock:
            return "eSpeak NG " + _native().espeak_Info(None).decode() + " (native)"
    result = subprocess.run(["node", str(NODE_SCRIPT), "--version"], capture_output=True, text=True, timeout=30)
    return result.stdout.strip().splitlines()[0] if result.stdout.strip() else ESPEAK_BUILD
