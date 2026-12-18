"""Streaming for conversations: text that arrives piece by piece (from a language model) -> audio piece by piece.

The model is not autoregressive. It makes a whole utterance in one call, about 10 ms for a short sentence on four
CPU threads, so in a voice conversation the delay is in waiting for text, not in the model. ``speak_stream``
therefore speaks as soon as there is something complete to say: the first clause of the answer on its own
("Hm, gute Frage." starts with "Hm,"), then every sentence as soon as it is complete. A clause read alone gets a
little less sentence melody than the whole sentence, which is why only the first one is cut off.

Command line, text from standard input and 16-bit audio to standard output::

    some-llm | python -m tiny_voca.stream --checkpoint weights/tiny-voca-de.pt | aplay -q -f S16_LE -r 24000 -c 1
"""
import argparse
import codecs
import os
from pathlib import Path
import sys
import time

import torch

from .infer import PEAK, limit_peak, load_model, match_frontend, speak_text
from .lead_in import trim_lead_in
from .text import FRONTEND_VARIABLE, FRONTENDS, NothingToPronounce, set_frontend
from .vocos import add_vocos_arguments, vocos_from_arguments
from .textsplit import Chunker  # noqa: F401  (part of this module's interface)


def speak_stream(model, chunks, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, peak=PEAK, vocos=None,
                 first_clause=True, trim_start=True, style=None):
    """Text chunks (any iterable of strings, e.g. a language model's tokens) -> ``(text, audio)`` per piece.

    Each piece is read with ``speak_text`` as soon as the ``Chunker`` lets it out, so its audio can play while the
    next text is still coming. Pieces with nothing to pronounce are skipped. Each piece is scaled down on its own
    when it peaks above ``peak`` (``None``: as the model made it). ``vocos`` as in ``speak_text``; every piece
    carries the AI-generated mark. ``trim_start`` cuts the silence before the first sound of the first piece
    (``lead_in``), which is otherwise about 150 ms of waiting; later pieces keep theirs as the pause between them.
    """
    chunker = Chunker(first_clause)
    count = 0

    def say(piece):
        nonlocal count
        try:
            wave, _ = speak_text(model, piece, voice, speed, pitch_shift, seed + count, pitch_range, peak=None, vocos=vocos, style=style)
        except NothingToPronounce:
            return None
        if count == 0 and trim_start:
            wave = trim_lead_in(wave, model.config.sample_rate)
        count += 1
        return piece, (wave if peak is None else limit_peak(wave, peak))

    for chunk in chunks:
        for piece in chunker.feed(chunk):
            spoken = say(piece)
            if spoken:
                yield spoken
    for piece in chunker.close():
        spoken = say(piece)
        if spoken:
            yield spoken


def _stdin_text():
    """Standard input as it arrives, not line by line."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while True:
        data = os.read(sys.stdin.fileno(), 4096)
        if not data:
            break
        yield decoder.decode(data)
    tail = decoder.decode(b"", final=True)
    if tail:
        yield tail


def main():
    parser = argparse.ArgumentParser(description="Speak text from standard input as it arrives; 16-bit mono audio "
                                                 "at the model's sample rate goes to standard output")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--voice", default=None, help="Speaker name from the checkpoint (default: the first)")
    parser.add_argument("--style", default=None, help="Default delivery style/emotion for models with styles")
    parser.add_argument("--speed", type=float, default=1)
    add_vocos_arguments(parser)
    parser.add_argument("--whole-sentences", action="store_true", help="Do not speak the first clause on its own")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frontend", choices=FRONTENDS, help="Phonemizer (default: the one the checkpoint was trained with)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.frontend:
        set_frontend(args.frontend)
    elif FRONTEND_VARIABLE not in os.environ:
        match_frontend(args.checkpoint)
    model = load_model(args.checkpoint)
    voice = args.voice or model.config.speakers[0]
    if voice not in model.config.speakers:
        parser.error(f"--voice must be one of {', '.join(model.config.speakers)}")
    vocos = vocos_from_arguments(args, args.checkpoint)
    out = sys.stdout.buffer
    clock = time.perf_counter()
    for text, wave in speak_stream(model, _stdin_text(), voice, args.speed, vocos=vocos,
                                   first_clause=not args.whole_sentences, style=args.style):
        done = time.perf_counter()
        out.write((wave.clamp(-1, 1) * 32767).round().to(torch.int16).numpy().tobytes())
        out.flush()
        print(f"{(done - clock) * 1000:6.0f} ms  {len(wave) / model.config.sample_rate:5.2f} s  {text}", file=sys.stderr)


if __name__ == "__main__":
    main()
