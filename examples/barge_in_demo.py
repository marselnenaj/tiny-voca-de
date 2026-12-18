#!/usr/bin/env python3
"""Minimal voice-agent streaming & barge-in (mid-sentence interrupt) example for tiny-voca-de.

Demonstrates:
  1. Streaming 20 ms PCM frames with ~15-20 ms time-to-first-audio on CPU.
  2. Instant mid-sentence interruption via a threading.Event (e.g. triggered by Silero VAD
     when the user starts speaking), applying a click-free 10 ms raised-cosine fade-out
     and dropping all queued clauses immediately.

Usage:
    TINY_VOCA_FRONTEND=de python examples/barge_in_demo.py --checkpoint tiny-voca-de.pt
"""
import argparse
import threading
import time
from pathlib import Path

from tiny_voca.infer import load_model, match_frontend, speak_stream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--voice", default="DE-F")
    ap.add_argument("--interrupt-after-ms", type=float, default=450.0,
                    help="Simulate a VAD barge-in interrupt after N ms of playback")
    args = ap.parse_args()

    match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, device="cpu")

    cancel = threading.Event()
    # Simulated LLM clause stream
    llm_clauses = [
        "[warm] Alles klar, ich erkläre dir kurz, wie das Streaming auf der CPU funktioniert.",
        "Jeder Satz wird in wenigen Millisekunden synthetisiert und in zwanzig Millisekunden Frames ausgegeben.",
        "Wenn du mich mitten im Satz unterbrichst, breche ich sofort sauber ab.",
    ]

    t0 = time.perf_counter()
    first_chunk_ms = None
    played_ms = 0.0

    for chunk in speak_stream(model, llm_clauses, args.voice, chunk_ms=20, fade_out_ms=10, cancel=cancel):
        if first_chunk_ms is None and chunk.audio.numel() > 0:
            first_chunk_ms = (time.perf_counter() - t0) * 1000.0
            print(f"TTFA (time to first 20 ms audio frame): {first_chunk_ms:.1f} ms")
        played_ms += chunk.audio.numel() / chunk.sample_rate * 1000.0
        if chunk.interrupted:
            print(f"BARGE-IN at {played_ms:.0f} ms (smooth 10 ms fade-out, remaining clauses dropped!)")
            break
        if played_ms >= args.interrupt_after_ms:
            # In a real voice agent, Silero VAD sets this Event from the microphone thread!
            cancel.set()


if __name__ == "__main__":
    main()
