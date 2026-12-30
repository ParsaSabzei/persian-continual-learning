"""Compare two local, trusted checkpoints. Timings are intentionally excluded."""
import argparse
from pathlib import Path
import torch


def compare(a, b, path="root"):
    if type(a) is not type(b):
        raise AssertionError(f"Different types at {path}")
    if isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or not torch.equal(a, b):
            raise AssertionError(f"Tensor mismatch at {path}")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f"Different keys at {path}")
        for key in a:
            compare(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(f"Different lengths at {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
    elif a != b:
        raise AssertionError(f"Mismatch at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs=2, type=Path)
    args = parser.parse_args()
    a, b = [torch.load(d / "latest.pt", weights_only=True, map_location="cpu", mmap=True)
            for d in args.folders]
    for state in (a, b):
        for row in state["report"]["updates"]:
            for key in ("seconds", "tokens_per_second", "peak_allocated_gib"):
                row.pop(key)
    compare(a, b)
    print("Exact match: weights, optimizer state, RNG states, per-step losses and validation.")


if __name__ == "__main__":
    main()
