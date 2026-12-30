"""Recompute the evidence in the report from the saved runs. Run from repo root."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.bootstrap import comparisons
from src.day10_report import tables

R = Path("results")
OUT = R / "report"
EOS = 151643
TEST = ["base", "replay0", "replay10", "replay20"]


def load(path):
    return json.loads(Path(path).read_text())


def export_eos(packed):
    """Optional. Reconstruct the public count file from the original packed data."""
    path = packed / "en_validation.npy"
    record = load(R / "reference/manifest.json")["splits"]["en_validation"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("English validation array differs from the original")
    array = np.load(path, allow_pickle=False)
    counts = (array == EOS).sum(axis=1)
    pd.DataFrame(dict(block=range(len(array)), eos=counts)).to_csv(R / "eos.csv", index=False)


def test_statistics():
    articles = pd.read_csv(R / "day5/article_sums.csv", float_precision="round_trip")
    summary = pd.read_csv(R / "day5/summary.csv")
    pairs = []
    for i, lang in enumerate(["fa", "en"]):
        a = articles.loc[articles.language == lang]
        assert a.page_id.nunique() == len(a) == (107, 110)[i]
        assert a.targets.sum() == 128 * 511
        sums, counts = a[TEST].to_numpy(), a.targets.to_numpy()
        check = summary[summary.language == lang].set_index("model").loc[TEST]
        np.testing.assert_allclose(sums.sum(0) / counts.sum(), check.nll, atol=1e-12, rtol=0)
        for row in comparisons(TEST, counts, sums, seed=42+i):
            pairs.append(dict(language=lang, **row))
    data = pd.DataFrame(pairs)
    pd.testing.assert_frame_equal(data, pd.read_csv(R / "day5/paired.csv"), atol=1e-10, rtol=0)
    for endpoint in ["low95", "high95"]:
        data["ppl_" + endpoint] = 100 * np.expm1(data[endpoint])
    data.to_csv(OUT / "test.csv", index=False)


def validation():
    logs = {"replay"+p: d for p, d in load(R / "day6/history.json")["runs"].items()}
    for key, name in [("uniform","ewc001"), ("uniform003","ewc003"),
                      ("l2_01","l2_01"), ("l2_1","l2_1")]:
        logs[key] = load(R / f"day7/{name}.json")
    for key in ["random", "risk"]:
        logs[key] = load(R / f"day10/{key}/metrics.json")
    scores = {"base": {}}
    trajectory = []
    for name, run in logs.items():
        scores[name] = {}
        assert len(run["updates"]) == 490 and run["config"]["seed"] == 42
        for lang in ["en", "fa"]:
            for step, pair in run["validation"].items():
                a = np.asarray(pair[lang]["block_losses"])
                assert a.shape == (64,) and np.isfinite(a).all()
                if step == "0":
                    np.testing.assert_allclose(scores["base"].setdefault(lang, a), a, atol=1e-10)
                if step == "490":
                    scores[name][lang] = a
                trajectory.append(dict(model=name, language=lang, step=int(step), nll=a.mean()))
    pd.DataFrame(trajectory).to_csv(OUT / "curves.csv", index=False)
    # Use the original grouped bootstrap on the same six checkpoints.
    subset = ["base", "replay0", "uniform", "uniform003", "random", "risk"]
    for key, rows in tables({m: scores[m] for m in subset}).items():
        pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.read_csv(R / f"day10/{key}.csv"),
                                      check_dtype=False, atol=1e-10, rtol=0)
    changes = []
    for name, d in scores.items():
        delta = d["en"] - scores["base"]["en"]
        gain = (scores["base"]["fa"] - d["fa"]).mean()
        total = (scores["base"]["fa"] - scores["replay0"]["fa"]).mean()
        changes.append(dict(model=name, fa=d["fa"].mean(), en=d["en"].mean(),
                            gain_pct=100*gain/total, harmed=sum(delta > 0),
                            worst8=np.sort(delta)[-8:].mean()))
    pd.DataFrame(changes).to_csv(OUT / "validation.csv", index=False)
    en = pd.DataFrame({k: v["en"] for k, v in scores.items()})
    en["early"] = np.array(logs["risk"]["validation"]["50"]["en"]["block_losses"]) - en.base
    en.index.name = "block"
    return en


def vulnerability(en):
    eos = pd.read_csv(R / "eos.csv").set_index("block")
    assert set(eos.index) == set(en.index) and eos.index.is_unique
    en = en.join(eos)
    late = en.risk - en.base
    harmed = late > 0
    # Compare every positive against every negative. Split credit on tied scores.
    def differences(values):
        return values[harmed].to_numpy()[:, None] - values[~harmed].to_numpy()
    def wins(values):
        d = differences(values)
        return (d > 0) + 0.5*(d == 0)
    matched = differences(en.eos) == 0
    stats = dict(auc=wins(en.early).mean(), eos_auc=wins(-en.eos).mean(),
                 matched_wins=wins(en.early)[matched].sum(), matched_pairs=int(matched.sum()),
                 later_rho=en.early.rank().corr((late-en.early).rank()),
                 identical_harm=bool(((en.uniform > en.base) == harmed).all()
                                    and ((en.random > en.base) == harmed).all()))
    pilot = pd.read_csv(R / "day10/pilot.csv")
    top = pilot.sort_values(["delta","block"], ascending=[False,True]).head(16)
    assert set(top.block) == set(pilot.loc[pilot.risk == 3, "block"])
    stats["overlap"] = int((top.random == 3).sum())
    en.to_csv(OUT / "english.csv")
    (OUT / "ranking.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed", type=Path, help="Recompute EOS counts from data/packed")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.packed:
        export_eos(args.packed)
    test_statistics()
    vulnerability(validation())
    print("Verified 12 test and 30 validation comparisons.")
