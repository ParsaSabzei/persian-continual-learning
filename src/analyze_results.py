"""Recompute the Day 5 tables from saved test scores, without a GPU."""
import csv
from pathlib import Path

import numpy as np

from .bootstrap import article_totals, comparisons

NAMES = ["base", "replay0", "replay10", "replay20"]


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(folder):
    summary, paired, articles, blocks, tradeoff = [], [], [], [], []
    with np.load(folder / "targets.npz") as data:
        if data["models"].tolist() != NAMES:
            raise ValueError("Unexpected checkpoint order")
        for i, lang in enumerate(("fa", "en")):
            scores = data[lang].astype(np.float64)
            owners = data[lang+"_owners"]
            pages, counts, sums = article_totals(scores, owners)
            if scores.shape != (4, 128, 511) or len(pages) != (107, 110)[i]:
                raise ValueError(f"Unexpected Day 5 dimensions for {lang}")
            for page, count, totals in zip(pages, counts, sums):
                articles.append(dict(language=lang, page_id=page, targets=count,
                                     **dict(zip(NAMES, totals))))
            for j, means in enumerate(scores.mean(axis=2).T):
                blocks.append(dict(language=lang, block=j, **dict(zip(NAMES, means))))

            # Keep all blocks for the primary analysis. One fixed mask for sensitivity.
            keep = np.ones(128, dtype=bool)
            keep[data[lang+"_flagged"]] = False
            for name, x in zip(NAMES, scores):
                nll = x.mean()
                summary.append(dict(language=lang, model=name, targets=x.size,
                                    nll=nll, ppl=np.exp(nll), matched_chunks=int(data[lang+"_matches"]),
                                    unflagged_blocks=keep.sum(),
                                    unflagged_nll=x[keep].mean() if keep.any() else None))
                print(f"{lang} {name:8}  NLL {nll:.5f}  PPL {np.exp(nll):.4f}")
            for row in comparisons(NAMES, counts, sums, seed=42+i):
                paired.append(dict(language=lang, **row))

        fa = data["fa"].mean(axis=(1, 2), dtype=np.float64)
        en = data["en"].mean(axis=(1, 2), dtype=np.float64)
        for i in range(1, 4):
            gain = fa[0] - fa[i]
            tradeoff.append(dict(model=NAMES[i], persian_gain=gain,
                                 english_forgetting=en[i]-en[0], english_benefit_vs_0=en[1]-en[i],
                                 persian_gain_retained_pct=100*gain/(fa[0]-fa[1]) if fa[0]>fa[1] else None))

    for filename, rows in [("summary", summary), ("paired", paired), ("tradeoff", tradeoff),
                           ("article_sums", articles), ("block_means", blocks)]:
        save_csv(folder / (filename+".csv"), rows)
    print(f"Saved tables in {folder}. In paired.csv, negative favors the first model.")


if __name__ == "__main__":
    analyze(Path("results/day5"))
