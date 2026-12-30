"""Validation only. Compare the same 64 blocks and keep English tail risk visible."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .analyze_results import save_csv

OUT = Path("results/day10")


def final_scores(log, expected, base):
    if log["config"] != expected:
        raise ValueError("Wrong method, pilot, Fisher or run configuration")
    if (len(log["updates"]) != 490 or any(row["step"] != step or row["english_blocks"] != 0
            for step, row in enumerate(log["updates"], 1))):
        raise ValueError("Expected 490 completed Persian-only updates")
    result = {}
    for lang in ("fa", "en"):
        start = log["validation"]["0"][lang]["block_losses"]
        np.testing.assert_allclose(start, base[lang], rtol=0, atol=5e-4,
                                   err_msg=f"Recheck initial {lang} validation scores")
        end = log["validation"]["490"][lang]
        values = np.asarray(end["block_losses"], dtype=float)
        if values.shape != (64,) or end["targets"] != 64*511 or not np.isfinite(values).all():
            raise ValueError("Invalid final validation scores")
        np.testing.assert_allclose(values.mean(), end["loss"], rtol=0, atol=1e-8)
        result[lang] = values
    return result


def metrics(values, base):
    delta = values - base
    return dict(nll=values.mean(axis=-1), harmed=(delta > 0).sum(axis=-1),
                worst8=np.sort(delta, axis=-1)[..., -8:].mean(axis=-1))


def tables(scores):
    summary, paired, blocks = [], [], []
    gain = np.mean(scores["base"]["fa"]) - np.mean(scores["replay0"]["fa"])
    if gain <= 0:
        raise ValueError("Expected a positive reference Persian gain")
    # Keep four adjacent blocks together. Reuse each draw for every method.
    rng = np.random.default_rng(91)
    groups = rng.integers(16, size=(30000, 16))
    idx = (4*groups[..., None] + np.arange(4)).reshape(len(groups), 64)
    for lang in ("en", "fa"):
        data = {m: np.asarray(v[lang], float) for m, v in scores.items()}
        base = data["base"]
        point, draws = {}, {}
        for m, values in data.items():
            point[m] = metrics(values, base)
            draws[m] = metrics(values[idx], base[idx])
            summary.append(dict(language=lang, model=m, **point[m],
                                delta_vs_base=(values-base).mean(),
                                gain_retained_pct=100*(base-values).mean()/gain if lang=="fa" else None))
        for i in range(64):
            blocks.append(dict(language=lang, block=i, **{m: v[i] for m, v in data.items()}))
        for a,b in [("risk","uniform"), ("risk","random"), ("random","uniform"),
                    ("risk","uniform003"), ("risk","replay0")]:
            for k in ("nll", "harmed", "worst8"):
                lo, hi = np.quantile(draws[a][k]-draws[b][k], [.025, .975])
                paired.append(dict(language=lang, first=a, second=b, metric=k,
                                   delta=point[a][k]-point[b][k], low95=lo, high95=hi))
    return {"summary": summary, "paired": paired, "validation_blocks": blocks}


def report(root, ref, plan, plan_id, strength):
    scores = ref["scores"].copy()
    for method in ("random", "risk"):
        expected = dict(ref["config"], method=method, strength=strength, plan_sha256=plan_id,
                        fisher_sha256=plan["caches"][method]["sha256"])
        log = json.loads((root/method/"metrics.json").read_text())
        scores[method] = final_scores(log, expected, scores["base"])
    files = tables(scores)
    files["pilot"] = plan["blocks"]
    for row in files["summary"]:
        print(f"{row['language']} {row['model']:11}  NLL {row['nll']:.6f}  "
              f"worse than base {row['harmed']}/64  worst 8 {row['worst8']:+.6f}")
    OUT.mkdir(exist_ok=True, parents=True)
    temp = OUT/"day10-results.tmp"
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for name, rows in files.items():
            path = OUT/(name+".csv")
            save_csv(path, rows)
            z.write(path, path.name)
        z.write(root/"plan.json", "plan.json")
        for method in ("risk", "random"):
            z.write(root/method/"metrics.json", method+"/metrics.json")
    temp.replace(OUT/"day10-results.zip")
    print("Share results/day10/day10-results.zip. No weights or raw text included.")
