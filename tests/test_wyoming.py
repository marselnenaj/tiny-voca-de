"""The Wyoming server (Home Assistant): describe, a whole text, and a text stream, over a real socket.

The model is replaced by a fake that returns a fixed number of samples per piece, so no ONNX file or phonemizer is
needed. ``OnnxVoice`` itself is the released graph behind the same calls as the README's ONNX example.
"""
import argparse
import asyncio
from functools import partial
import os
import tempfile
import unittest

import numpy as np

try:
    import wyoming  # noqa: F401
except ImportError:
    wyoming = None

from tiny_voca import wyoming_server as W
from tiny_voca.lead_in import KEEP_SECONDS


class FakeVoice:
    voices = ["DE-F", "DE-M"]
    sample_rate = 24000

    def __init__(self):
        self.calls = []

    def speak(self, text, voice, speed=1.0):
        self.calls.append((text, voice))
        return np.full(3000, 0.5, np.float32)


def options(**changes):
    args = argparse.Namespace(voice="DE-F", speed=1.0, whole_sentences=False, no_streaming=False)
    vars(args).update(changes)
    return args


@unittest.skipIf(wyoming is None, "needs the wyoming package (pip install 'tiny-voca-de[wyoming]')")
class WyomingTests(unittest.TestCase):
    def converse(self, engine, args, requests, until):
        """Send ``requests`` (events) on one connection, read until an event of type ``until``."""
        from wyoming.client import AsyncClient
        from wyoming.server import AsyncServer

        async def go():
            path = os.path.join(tempfile.mkdtemp(), "tts.sock")
            server = AsyncServer.from_uri(f"unix://{path}")
            await server.start(partial(W.handler_class(), engine, args, W.info(engine, not args.no_streaming),
                                       asyncio.Lock()))
            try:
                async with AsyncClient.from_uri(f"unix://{path}") as client:
                    for event in requests:
                        await client.write_event(event)
                    events = []
                    while True:
                        event = await asyncio.wait_for(client.read_event(), 10)
                        events.append(event)
                        if event.type in until:
                            return events
            finally:
                await server.stop()

        return asyncio.run(go())

    def test_describe(self):
        from wyoming.info import Describe, Info
        events = self.converse(FakeVoice(), options(), [Describe().event()], ("info",))
        program = Info.from_event(events[-1]).tts[0]
        self.assertEqual(program.name, "tiny-voca-de")
        self.assertEqual([voice.name for voice in program.voices], ["DE-F", "DE-M"])
        self.assertEqual(program.voices[0].languages, ["de"])
        self.assertTrue(program.supports_synthesize_streaming)

    def test_whole_text_is_one_audio_stream(self):
        from wyoming.audio import AudioChunk
        from wyoming.tts import Synthesize, SynthesizeVoice
        engine = FakeVoice()
        text = "Hm, gute Frage. Das Licht ist aus."
        events = self.converse(engine, options(), [Synthesize(text, SynthesizeVoice(name="DE-M")).event()],
                               ("audio-stop",))
        types = [event.type for event in events]
        self.assertEqual(types[0], "audio-start")
        self.assertEqual(types.count("audio-start"), 1)
        self.assertEqual(engine.calls, [("Hm,", "DE-M"), ("gute Frage.", "DE-M"), ("Das Licht ist aus.", "DE-M")])
        audio = b"".join(AudioChunk.from_event(e).audio for e in events if e.type == "audio-chunk")
        self.assertEqual(len(audio), 3 * 3000 * 2)
        self.assertEqual(AudioChunk.from_event(events[1]).rate, 24000)

    def test_stream_speaks_while_text_arrives(self):
        from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeVoice
        engine = FakeVoice()
        text = "Hm, gute Frage. Morgen wird es sonnig"
        requests = [SynthesizeStart(SynthesizeVoice(name="unknown")).event()]
        requests += [SynthesizeChunk(text[i:i + 5]).event() for i in range(0, len(text), 5)]
        requests += [Synthesize(text).event(), SynthesizeStop().event()]   # the whole text again, as HA sends it
        events = self.converse(engine, options(), requests, ("synthesize-stopped",))
        self.assertEqual(engine.calls, [("Hm,", "DE-F"), ("gute Frage.", "DE-F"), ("Morgen wird es sonnig.", "DE-F")])
        types = [event.type for event in events]
        self.assertEqual(types.count("audio-start"), 3)
        self.assertEqual(types.count("audio-stop"), 3)
        self.assertEqual(types[-1], "synthesize-stopped")

    def test_only_the_first_piece_loses_its_leading_silence(self):
        from wyoming.audio import AudioChunk
        from wyoming.tts import Synthesize
        engine = FakeVoice()
        engine.speak = lambda text, voice, speed=1.0: np.concatenate((np.zeros(7200, np.float32), np.full(3000, 0.5, np.float32)))
        keep = int(KEEP_SECONDS * 24000)
        for _ in range(2):                                      # every answer starts at once, not only the first
            events = self.converse(engine, options(), [Synthesize("Hm, gute Frage. Das Licht ist aus.").event()], ("audio-stop",))
            audio = np.frombuffer(b"".join(AudioChunk.from_event(e).audio for e in events if e.type == "audio-chunk"), "<i2")
            self.assertEqual(len(audio), (keep + 3000) + 2 * (7200 + 3000))
            self.assertTrue((audio[:keep] == 0).all() and audio[keep] > 0)

    def test_whole_sentences_and_errors(self):
        from wyoming.tts import Synthesize

        class Broken(FakeVoice):
            def speak(self, text, voice, speed=1.0):
                raise RuntimeError("no audio")

        engine = FakeVoice()
        self.converse(engine, options(whole_sentences=True), [Synthesize("Hm, gute Frage.").event()], ("audio-stop",))
        self.assertEqual(engine.calls, [("Hm, gute Frage.", "DE-F")])
        with self.assertLogs("tiny_voca.wyoming", "ERROR"):
            events = self.converse(Broken(), options(), [Synthesize("Hallo.").event()], ("error",))
        self.assertEqual(events[-1].data["code"], "RuntimeError")


class PcmTests(unittest.TestCase):
    def test_pcm16_clips(self):
        data = W.pcm16(np.array([0.0, 2.0, -2.0], np.float32))
        self.assertEqual(np.frombuffer(data, "<i2").tolist(), [0, 32767, -32767])


if __name__ == "__main__":
    unittest.main()
