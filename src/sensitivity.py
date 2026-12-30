"""Recompute validation means on the fixed subset without detected matches."""
import argparse
import json
import math
from pathlib import Path


def summarize(block_losses, excluded):
    kept = [v for i, v in enumerate(block_losses) if i not in excluded]
    if not kept:
        raise ValueError("No blocks left")
    nll = math.fsum(kept)/len(kept)
    return dict(blocks=len(kept), loss=nll, perplexity=math.exp(nll))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="?", type=Path, default=Path("results/baseline.json"))
    args = parser.parse_args()
    root = Path("results/reference")
    overlap = json.loads((root/"overlap.json").read_text())
    manifest = json.loads((root/"manifest.json").read_text())
    metrics = json.loads(args.metrics.read_text())["validation"]
    for lang in ("fa", "en"):
        ref = manifest["splits"][lang+"_validation"]
        scores = metrics[lang]["block_losses"]
        if metrics[lang]["array_sha256"] != ref["sha256"] or len(scores) != ref["blocks"]:
            raise ValueError("Expected complete reference validation arrays")
        print(lang, summarize(scores, set(overlap[lang]["affected_blocks"])))


if __name__ == "__main__":
    main()
