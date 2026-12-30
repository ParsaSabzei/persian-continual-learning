"""Score the two validation-selected checkpoints and measure Fisher-weighted drift."""
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .analyze_results import NAMES, save_csv
from .bootstrap import article_totals, comparisons
from .evaluate_test import REFERENCE, load_test_data, score
from .models import build
from .sources import SOURCES, STUDY, checksum

ROOT = Path("checkpoints/day7")
OUT = Path("results/day8")
# Lock the two methods BEFORE evaluating the test set. Other runs are drift-only.
SELECTED = ["l2-full-0.01", "ewc-full-0.001"]
OTHER = ["l2-full-0.1", "ewc-full-0.003"]
FISHER_ID = "d4ae8007ca4adc54f5cd9b799cf1d42b8417c81a70974151bdff894df5312c10"
# Exact Day 5 exports for the four reference models, ignoring CRLF versus LF.
DIGEST = {"article_sums": "c1db1bd93fe49e6b61e25056d2e83da2c9cdb94500b9b7de580bbd707614752c",
          "block_means": "f9811dc736549ca09b2ba078854a0d0c29544492723331228d24162cd395d278"}


def previous(table):
    path = Path("results/day5") / (table + ".csv")
    text = path.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != DIGEST[table]:
        raise ValueError(f"{path} differs from the original study export. Check before combining.")
    return list(csv.DictReader(text.splitlines()))


def checkpoint(name):
    replay = name.startswith("replay")
    folder = Path("checkpoints/day4") if replay else ROOT
    path = folder / name / "latest.pt"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    rep = state["report"]
    expected = dict(model=STUDY["base_model"], revision=SOURCES["model_revision"],
                    data=checksum(REFERENCE), steps=490, seed=42, optimizer="AdamW8bit",
                    lr=1e-5, replay=int(name[6:]) if replay else 0)
    if not replay:
        method, _, strength = name.split("-")
        expected.update(method=method, strength=float(strength))
        if method == "ewc":
            expected["fisher_sha256"] = FISHER_ID
    if (any(rep["config"].get(k) != v for k,v in expected.items()) or
            len(rep["updates"]) != 490 or rep["updates"][-1]["step"] != 490):
        raise ValueError(f"Check the final checkpoint and run settings in {path}")
    return state["model"]


@torch.no_grad()
def drift(model, weights, fisher):
    # named_parameters counts the tied input/output matrix once.
    distance, weighted = 0., 0.
    for name,p in model.named_parameters():
        w = weights[name]
        f = fisher[name]
        if w.shape != p.shape or f.shape != p.shape:
            raise ValueError(f"Shape mismatch for {name}")
        for i in range(0, p.numel(), 2**20):
            ix = slice(i, i + 2**20)
            d2 = (w.view(-1)[ix].double() - p.view(-1)[ix]).square()
            distance += d2.sum().item()
            weighted += (f.view(-1)[ix] * d2).sum().item()
    if not np.isfinite([distance,weighted]).all() or distance <= 0 or weighted < 0:
        raise ValueError("Invalid drift or unchanged weights")
    return dict(squared_l2=distance, weighted_squared_l2=weighted, Q=weighted/distance)


def combine_scores(lang, owners, flagged, scores, old_articles, old_blocks):
    pages, counts, new_sums = article_totals(np.asarray(scores,dtype=np.float64), owners)
    articles = [a for a in old_articles if a["language"] == lang]
    blocks = [b for b in old_blocks if b["language"] == lang]
    np.testing.assert_array_equal(pages, [int(a["page_id"]) for a in articles])
    np.testing.assert_array_equal(counts, [int(a["targets"]) for a in articles])
    np.testing.assert_array_equal(np.arange(len(owners)), [int(b["block"]) for b in blocks])
    old_sums = np.array([[float(a[m]) for m in NAMES] for a in articles])
    old_means = np.array([[float(b[m]) for m in NAMES] for b in blocks])
    sums = np.column_stack((old_sums, new_sums))
    means = np.column_stack((old_means, np.mean(scores,axis=2,dtype=np.float64).T))
    nll = sums.sum(axis=0)/counts.sum()
    np.testing.assert_allclose(means.mean(axis=0), nll, atol=1e-9)
    keep = ~np.isin(np.arange(len(owners)),flagged)
    names = NAMES + SELECTED
    summary = [dict(language=lang,model=m,targets=counts.sum(),nll=y,ppl=np.exp(y),
                    ppl_change_pct=100*np.expm1(y-nll[0]),unflagged_nll=means[keep,i].mean())
               for i,(m,y) in enumerate(zip(names,nll))]
    paired = [dict(language=lang,**row) for row in comparisons(names,counts,sums,42 if lang=="fa" else 43)]
    return summary, paired


def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise SystemExit("Use the original CUDA environment on the laptop.")
    articles, blocks = previous("article_sums"), previous("block_means")
    for name in SELECTED:
        checkpoint(name)
    model = build("base")  # CPU while measuring drift
    drift_rows = []
    cache = ROOT/"fisher.pt"
    if cache.exists() and checksum(cache)==FISHER_ID:
        fisher = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)["weights"]
        for name in NAMES[1:] + OTHER + SELECTED:
            try:
                weights = checkpoint(name)
            except FileNotFoundError:
                if name in SELECTED:
                    raise
                print("Missing optional drift checkpoint",name)
                continue
            drift_rows.append(dict(model=name, **drift(model, weights, fisher)))
            print(name, "Q =", drift_rows[-1]["Q"], flush=True)
            del weights
        del fisher
    else:
        print("Original Fisher cache missing or changed. Skipping weighted drift only.")

    data = {lang:load_test_data(lang) for lang in ["fa","en"]}
    model.cuda().eval()
    scores = {"fa":[], "en":[]}
    for name in SELECTED:
        model.load_state_dict(checkpoint(name), strict=True)
        for lang in data:
            print(name,lang,flush=True)
            scores[lang].append(score(model, data[lang][0]))

    summary, paired = [], []
    for lang,(_,owners,overlap) in data.items():
        s,p = combine_scores(lang,owners,overlap["affected_blocks"],scores[lang],articles,blocks)
        summary.extend(s)
        paired.extend(p)
    OUT.mkdir(exist_ok=True, parents=True)
    save_csv(OUT/"summary.csv",summary)
    save_csv(OUT/"paired.csv",paired)
    files = ["summary.csv","paired.csv"]
    if drift_rows:
        save_csv(OUT/"drift.csv",drift_rows)
        files.append("drift.csv")
    np.savez_compressed(OUT/"new_scores.npz", models=SELECTED, **scores)
    with ZipFile(OUT/"day8-results.zip","w") as archive:
        for f in files:
            archive.write(OUT/f,f)
    print("Share results/day8/day8-results.zip. No weights are included.")


if __name__=="__main__":
    main()
