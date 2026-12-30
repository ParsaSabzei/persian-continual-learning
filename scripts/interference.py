"""One shared weight, two next-token prediction tasks. Python 3.9+."""
import argparse
import math


def loss(w, target):
    # Binary cross-entropy from a logit, written to avoid overflow.
    return max(w, 0) - target * w + math.log1p(math.exp(-abs(w)))


def gradient(w, target):
    return (1 + math.tanh(w / 2)) / 2 - target


def step(w, fa, en, replay, lr):
    g_fa, g_en = gradient(w, fa), gradient(w, en)
    delta = -lr * ((1 - replay) * g_fa + replay * g_en)
    return (delta, g_en * delta, loss(w + delta, en) - loss(w, en),
            loss(w, fa) - loss(w + delta, fa))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fa", type=float, default=0.6, help="FA frequency of token A")
    parser.add_argument("--en", type=float, default=0.1, help="EN frequency of token A")
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--w", type=float, default=0.0, help="starting logit")
    args = parser.parse_args()
    if not (0 <= args.fa <= 1 and 0 <= args.en <= 1 and
            0 < args.lr < math.inf and math.isfinite(args.w)):
        parser.error("Use frequencies in [0,1], finite w and finite positive lr.")
    print("Toy data only. Positive EN change means worse English.")
    print(f"FA gradient {gradient(args.w, args.fa):+.4f}   EN gradient {gradient(args.w, args.en):+.4f}")
    print("Replay    change in w    predicted EN    actual EN     FA gain")
    for p in (0, 0.1, 0.2, 0.3):
        values = step(args.w, args.fa, args.en, p, args.lr)
        print(f"{p:6.0%}" + "".join(f"{v:+14.6f}" for v in values))
