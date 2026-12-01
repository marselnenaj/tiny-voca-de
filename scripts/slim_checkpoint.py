"""A training checkpoint to fine-tune from, without the state only an exact resume needs.

    python scripts/slim_checkpoint.py runs/de/last.pt tiny-voca-de-train.pt

Keeps the model, the auxiliary mel head, the trained discriminators, the recipe and the data fingerprints, which is
what ``python -m tiny_voca.train --init-from`` reads. Drops the optimizer moments, the sampler position and the random
generator states (about two thirds of the file). A run branched from it starts with fresh optimizer moments, as a
branch with a changed voice list does anyway; it cannot be ``--resume``d.
"""
import argparse
from pathlib import Path

import torch

KEEP = ("format_version", "config", "frontend", "annotation", "step", "datasets", "recipe", "system", "critics")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="A run's last.pt or step-*.pt")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    missing = [key for key in KEEP if key not in state]
    if missing:
        raise SystemExit(f"not a training checkpoint (missing {', '.join(missing)}); an exported model cannot be slimmed")
    slim = {key: state[key] for key in KEEP}
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(slim, temporary)
    temporary.replace(args.output)
    print(f"{args.output}: step {slim['step']}, voices {', '.join(slim['config']['speakers'])}, "
          f"{args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
