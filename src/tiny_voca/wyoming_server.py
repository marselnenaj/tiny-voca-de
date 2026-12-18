"""Wyoming server: tiny-voca-de as a local voice for Home Assistant and other Wyoming clients.

It runs the released ONNX model with ONNX Runtime and needs no PyTorch, so it fits on a Raspberry Pi next to Home
Assistant::

    pip install 'tiny-voca-de[wyoming]'
    tiny-voca-wyoming --model weights/tiny-voca-de.onnx --uri tcp://0.0.0.0:10200

In Home Assistant: Settings, Devices & services, Add integration, Wyoming Protocol, then this machine's address and
port 10200. The voices of the model (DE-F, DE-M) appear as voices of the text-to-speech entity.

Home Assistant can stream an answer while its language model is still writing it (synthesize-start, -chunk, -stop).
The server then speaks the first clause and every sentence as soon as they are complete (``textsplit.Chunker``, the
same rule as ``tiny_voca.stream``). A whole text (synthesize) is read sentence by sentence, and each sentence is sent
as soon as it is ready. The AI-generated mark is part of the ONNX graph, so every answer carries it.
"""
import argparse
import asyncio
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np

from .lead_in import trim_lead_in
from .text import DE_REVISIONS, NothingToPronounce, frontend_fingerprint, phonemize, set_de_revision
from .textsplit import Chunker, finished, sentences, shorter

PEAK = 0.99                     # the loudest sample of each piece, as in infer.limit_peak
SAMPLES_PER_CHUNK = 2048        # 16-bit samples per audio-chunk event
URL = "https://github.com/marselnenaj/tiny-voca-de"
LOG = logging.getLogger("tiny_voca.wyoming")


class OnnxVoice:
    """The released ONNX model (``tiny-voca-de.onnx`` with ``tiny-voca-de.json`` next to it) behind ``speak``."""

    def __init__(self, model, threads=0):
        import onnxruntime as ort

        model = Path(model)
        self.meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
        wanted = self.meta.get("frontend_fingerprint")
        for revision in DE_REVISIONS:            # the German front end revision this model was trained with
            if not wanted or wanted == frontend_fingerprint():
                break
            set_de_revision(revision)
        if wanted and wanted != frontend_fingerprint():
            raise ValueError(f"{model.name} was trained with another phoneme front end than this tiny-voca-de; "
                             "use the model from the same release as the package")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.voices = list(self.meta["voices"])
        self.styles = list(self.meta.get("styles") or [])
        self.sample_rate = int(self.meta["sample_rate"])
        self.limit = int(self.meta["max_tokens"]) - 12      # the same margin as infer.speak_text

    def _run(self, phones, voice, speed, style_index=0):
        one = lambda value: np.array([value], np.float32)
        feed = {
            "tokens": np.array([phones.ids], np.int64), "stress": np.array([phones.stress], np.int64),
            "voice": np.array([self.voices.index(voice)], np.int64),
            "speed": one(speed), "pitch_shift": one(0.0), "pitch_range": one(1.0),
        }
        if self.styles:
            feed["style"] = np.array([style_index], np.int64)
        audio = self.session.run(["audio"], feed)[0][0]
        if not np.isfinite(audio).all():
            raise RuntimeError("model produced non-finite audio")
        return audio.astype(np.float32)

    def speak(self, text, voice, speed=1.0, style=None):
        """Text (usually one sentence or clause) -> float32 samples; empty when nothing in it can be pronounced.

        A sentence too long for one call is cut after commas, then between words, as in ``infer.speak_text``.
        """
        waves = []
        default_style = style or (self.styles[0] if self.styles else "neutral")

        def read(piece, piece_style):
            style_idx = 0
            if self.styles:
                from .expressive_de import extract_style, resolve_style
                piece_style, piece = extract_style(piece, default=piece_style, available=self.styles)
                if not piece:
                    return
                style_idx = self.styles.index(resolve_style(piece_style, self.styles))
            try:
                phones = phonemize(piece)
            except NothingToPronounce:
                return
            if len(phones) <= self.limit:
                try:
                    waves.append(self._run(phones, voice, speed, style_index=style_idx))
                    return
                except Exception as error:       # more frames than the graph takes: read it in smaller pieces
                    if not shorter(piece):
                        raise
                    LOG.debug("splitting %r: %s", piece[:40], error)
            pieces = shorter(piece)
            if not pieces:
                raise ValueError(f"one word is too long to speak: {piece[:40]!r}")
            for part in pieces:
                read(part, piece_style)

        for sentence in sentences(finished(text)):
            read(sentence, default_style)
        if not waves:
            return np.zeros(0, np.float32)
        wave = np.concatenate(waves)
        loudest = float(np.abs(wave).max())
        return wave * (PEAK / loudest) if loudest > PEAK else wave


def pcm16(wave):
    return (np.clip(wave, -1, 1) * 32767).round().astype("<i2").tobytes()


def info(engine, streaming=True):
    from wyoming.info import Attribution, Info, TtsProgram, TtsVoice

    attribution = Attribution(name="marselnenaj", url=URL)
    voices = [TtsVoice(name=name, attribution=attribution, installed=True, version=None, languages=["de"],
                       description=f"tiny-voca-de {name}") for name in engine.voices]
    program = TtsProgram(name="tiny-voca-de", attribution=attribution, installed=True, version=_version(),
                         description="Small German text-to-speech, runs on the CPU", voices=voices,
                         supports_synthesize_streaming=streaming)
    return Info(tts=[program])


def _version():
    try:
        from importlib.metadata import version
        return version("tiny-voca-de")
    except Exception:
        return None


def handler_class():
    """The event handler; built on first use so that importing this module does not need the wyoming package."""
    from wyoming.audio import AudioChunk, AudioStart, AudioStop
    from wyoming.error import Error
    from wyoming.info import Describe
    from wyoming.server import AsyncEventHandler
    from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeStopped

    class Handler(AsyncEventHandler):
        def __init__(self, engine, args, description, lock, *rest, **kwargs):
            super().__init__(*rest, **kwargs)
            self.engine, self.args, self.description, self.lock = engine, args, description, lock
            self.stream = None          # the Chunker of a running text stream
            self.first = True           # the next piece starts an answer: its leading silence is cut (lead_in)
            self.voice = args.voice

        def pick(self, voice):
            """The voice a request asks for, by name or speaker; the default for anything else."""
            for wanted in (voice.name, voice.speaker) if voice else ():
                if wanted in self.engine.voices:
                    return wanted
            return self.args.voice

        async def say(self, text, start=True, stop=True):
            """Speak ``text`` and send its audio; ``start``/``stop`` frame it with audio-start and audio-stop."""
            loop = asyncio.get_running_loop()
            async with self.lock:
                wave = await loop.run_in_executor(None, partial(self.engine.speak, text, self.voice, self.args.speed))
            if self.first and len(wave):
                wave = trim_lead_in(wave, self.engine.sample_rate)
                self.first = False
            fmt = dict(rate=self.engine.sample_rate, width=2, channels=1)
            if start:
                await self.write_event(AudioStart(**fmt).event())
            data = pcm16(wave)
            step = SAMPLES_PER_CHUNK * 2
            for i in range(0, len(data), step):
                await self.write_event(AudioChunk(audio=data[i:i + step], **fmt).event())
            if stop:
                await self.write_event(AudioStop().event())
            return len(wave) > 0

        async def handle_event(self, event):
            if Describe.is_type(event.type):
                await self.write_event(self.description.event())
                return True
            try:
                if Synthesize.is_type(event.type):
                    if self.stream is not None:      # sent next to a stream for older clients; the stream counts
                        return True
                    request = Synthesize.from_event(event)
                    self.voice = self.pick(request.voice)
                    chunker = Chunker(first_clause=not self.args.whole_sentences)
                    pieces = chunker.feed(" ".join(request.text.splitlines())) + chunker.close()
                    self.first = True
                    await self.write_event(AudioStart(rate=self.engine.sample_rate, width=2, channels=1).event())
                    for piece in pieces:
                        await self.say(piece, start=False, stop=False)
                    await self.write_event(AudioStop().event())
                    return True
                if self.args.no_streaming:
                    return True
                if SynthesizeStart.is_type(event.type):
                    self.voice = self.pick(SynthesizeStart.from_event(event).voice)
                    self.stream = Chunker(first_clause=not self.args.whole_sentences)
                    self.first = True
                    return True
                if SynthesizeChunk.is_type(event.type) and self.stream is not None:
                    for piece in self.stream.feed(SynthesizeChunk.from_event(event).text):
                        await self.say(piece)
                    return True
                if SynthesizeStop.is_type(event.type) and self.stream is not None:
                    for piece in self.stream.close():
                        await self.say(piece)
                    self.stream = None
                    await self.write_event(SynthesizeStopped().event())
                    return True
            except Exception as error:
                LOG.exception("synthesis failed")
                await self.write_event(Error(text=str(error), code=error.__class__.__name__).event())
                self.stream = None
                return True
            return True

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description="Wyoming text-to-speech server for tiny-voca-de (Home Assistant)")
    parser.add_argument("--model", type=Path, required=True, help="tiny-voca-de.onnx from the release, its .json next to it")
    parser.add_argument("--uri", default="tcp://0.0.0.0:10200", help="tcp://host:port, unix://path or stdio://")
    parser.add_argument("--voice", default=None, help="Default voice (default: the first of the model)")
    parser.add_argument("--speed", type=float, default=1.0, help="Speaking rate, 1 is normal")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for ONNX Runtime (0: its default)")
    parser.add_argument("--whole-sentences", action="store_true", help="Do not speak the first clause on its own")
    parser.add_argument("--no-streaming", action="store_true", help="Do not offer text streaming to clients")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    try:
        from wyoming.server import AsyncServer
    except ImportError:
        parser.error("the wyoming package is missing: pip install 'tiny-voca-de[wyoming]'")
    engine = OnnxVoice(args.model, args.threads)
    args.voice = args.voice or engine.voices[0]
    if args.voice not in engine.voices:
        parser.error(f"--voice must be one of {', '.join(engine.voices)}")
    engine.speak("Hallo.", args.voice)      # load eSpeak NG and warm up the graph before the first request
    description = info(engine, streaming=not args.no_streaming)
    server = AsyncServer.from_uri(args.uri)
    LOG.info("tiny-voca-de ready on %s, voices %s", args.uri, ", ".join(engine.voices))
    lock = asyncio.Lock()
    asyncio.run(server.run(partial(handler_class(), engine, args, description, lock)))


if __name__ == "__main__":
    main()
