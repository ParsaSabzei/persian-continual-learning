"""Persian-only training with an EWC or L2 penalty. Defaults to a 20-step pilot."""
import argparse
import math
from pathlib import Path

from .day4 import run

# Starting values for the pilot, not selected hyperparameters.
DEFAULTS = {"l2": 0.1, "ewc": 0.001}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=DEFAULTS)
    parser.add_argument("--strength", type=float, help="Fixed penalty coefficient λ")
    parser.add_argument("--full", action="store_true", help="490 updates instead of 20")
    args = parser.parse_args()
    strength = args.strength
    if strength is None:
        strength = DEFAULTS[args.method]
    if not math.isfinite(strength) or strength < 0:
        parser.error("Strength must be finite and nonnegative")
    mode = "full" if args.full else "pilot"
    folder = Path("checkpoints/day7") / f"{args.method}-{mode}-{strength}"
    run(folder, rate=0, pilot=not args.full, method=args.method, strength=strength)


if __name__ == "__main__":
    main()
