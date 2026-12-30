"""Audit every block, document boundary and source link without evaluating test data."""
import csv
from pathlib import Path
import json

import numpy as np

from .sources import PACKED, STUDY, checksum


def audit():
    manifest = json.loads((PACKED/"manifest.json").read_text())
    reference = json.loads(Path("results/reference/manifest.json").read_text())
    if manifest != reference:
        raise ValueError("This dataset differs from the Day 2 reference")
    hashes = set()
    links = []
    for lang in ("fa", "en"):
        ids = set()
        index = json.loads((PACKED/f"{lang}_articles.json").read_text())
        for split in ("train", "validation", "diagnostic", "test"):
            name = lang+"_"+split
            path = PACKED/(name+".npy")
            meta = manifest["splits"][name]
            if checksum(path) != meta["sha256"]:
                raise ValueError(f"{name} checksum mismatch")
            x = np.load(path, allow_pickle=False)
            if x.shape != (meta["blocks"], STUDY["sequence_length"]) or x.dtype != "<i4":
                raise ValueError(f"{name} shape or dtype mismatch")
            if not (0 <= x.min() and x.max() < 151936):
                raise ValueError("Out-of-range token")
            records = index[split]
            if len(records) != meta["articles"] or sum(r[2] for r in records) != x.size:
                raise ValueError(f"{name} article counts disagree with packed array")
            offset = 0
            for ident, key, size in records:
                if ident in ids or key in hashes:
                    raise ValueError(f"Duplicated article {lang}:{ident}")
                ids.add(ident)
                hashes.add(key)
                links.append([lang, split, offset, size, f"https://{lang}.wikipedia.org/?curid={ident}"])
                offset += size
                if offset < x.size and x.flat[offset-1] != 151643:
                    raise ValueError(f"Missing EOS after article {ident}")
            print(f"{name:16s} {len(records):4d} articles {len(x):4d} blocks {x.size:8d} tokens")
    with (PACKED/"attribution.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["language", "split", "start_token", "length", "article_url"])
        writer.writerows(links)
    print(f"Verified {len(hashes)} distinct articles across all eight arrays.")


if __name__ == "__main__":
    audit()
