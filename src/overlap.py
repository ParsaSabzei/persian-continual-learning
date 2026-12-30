"""Estimate repeated wording, without opening test data or changing the split."""
import json
from pathlib import Path
import numpy as np
from .sources import PACKED


def count_overlap(train, validation, size=32):
    # For each non-overlapping validation chunk, seek an exact match at any
    # token-aligned training offset. Flattening reconstructs the original stream.
    corpus = train.astype("<i4", copy=False).tobytes()
    chunks = validation.astype("<i4", copy=False).reshape(-1, size)
    matches = 0
    affected = set()
    for i, chunk in enumerate(chunks):
        pattern = chunk.tobytes()
        at = corpus.find(pattern)
        while at >= 0 and at % 4:
            at = corpus.find(pattern, at+1)
        if at >= 0:
            matches += 1
            affected.add(i * size // validation.shape[1])
    return dict(chunk_length=size, matches=matches, chunks=len(chunks),
                fraction=matches/len(chunks), affected_blocks=sorted(affected))


def main():
    report = {}
    for lang in ("fa", "en"):
        train = np.load(PACKED/f"{lang}_train.npy")
        val = np.load(PACKED/f"{lang}_validation.npy")
        report[lang] = count_overlap(train, val)
        report[lang+"_first784"] = count_overlap(train[:784], val)
    print(json.dumps(report, indent=2))
    Path("results").mkdir(exist_ok=True)
    Path("results/overlap.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
