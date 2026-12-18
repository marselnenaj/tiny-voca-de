# Changed for tiny-voca-de: Config and TinyVoca are imported on first use, so that the package loads without PyTorch (wyoming_server). Original: tiny-voca by n4ze3m (Apache-2.0).
"""tiny-voca: a small two-voice TTS trained from scratch.

The speech model loads no pretrained weights. A pretrained phoneme recogniser
is used only by the annotation step, and an ASR model only by evaluation.
"""

__all__ = ["Config", "TinyVoca"]


def __getattr__(name):
    if name == "Config":
        from .config import Config
        return Config
    if name == "TinyVoca":
        from .model import TinyVoca
        return TinyVoca
    raise AttributeError(f"module 'tiny_voca' has no attribute {name!r}")
