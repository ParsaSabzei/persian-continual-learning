"""Reproduce the paired intervals and audit the effects of repeated passages."""
import numpy as np
import pandas as pd

from .analyze_results import NAMES
from .bootstrap import comparisons
from .gradient_analysis import ROOT, OUT
from .overlap import count_overlap
from .sources import PACKED


def read(name):
    return pd.read_csv(ROOT.parent/"day5"/(name+".csv"))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    paired, summary = read("paired"), read("summary")
    articles, blocks, trade = read("article_sums"), read("block_means"), read("tradeoff")
    sensitivity, wins, flags = [], [], {}
    for seed, lang in enumerate(["fa", "en"], start=42):
        a = articles[articles.language==lang].sort_values("page_id")
        p = paired[paired.language==lang].reset_index(drop=True)
        s = summary[summary.language==lang].set_index("model").loc[NAMES]
        x = blocks[blocks.language==lang].sort_values("block")
        np.testing.assert_array_equal(x.block, np.arange(128))
        x = x[NAMES].reset_index(drop=True)
        assert a.targets.sum() == 128*511 and a.page_id.is_unique
        np.testing.assert_allclose(x.mean(), s.nll)
        np.testing.assert_allclose(np.exp(x.mean()), s.ppl)
        np.testing.assert_allclose(a[NAMES].sum()/a.targets.sum(), s.nll)
        check = pd.DataFrame(comparisons(NAMES, a.targets.to_numpy(), a[NAMES].to_numpy(), seed))
        pd.testing.assert_frame_equal(check, p[check.columns], atol=1e-10, rtol=1e-10)

        data = [np.load(PACKED/f"{lang}_{split}.npy") for split in ["train","test"]]
        match = count_overlap(*data)
        flags[lang] = match["affected_blocks"]
        flagged = x.index.isin(flags[lang])
        assert (s.matched_chunks == match["matches"]).all()
        assert (s.unflagged_blocks == (~flagged).sum()).all()
        np.testing.assert_allclose(x[~flagged].mean(), s.unflagged_nll)
        for label, rows in [("all",x), ("unflagged",x[~flagged]), ("flagged",x[flagged])]:
            for model in NAMES[1:]:
                gain = rows.base - rows[model]
                sensitivity.append(dict(language=lang, subset=label, blocks=len(rows), model=model,
                                        gain=gain.mean(), share_pct=100*gain.sum()/(x.base-x[model]).sum()))
            for row in p.itertuples():
                d = rows[row.first] - rows[row.second]
                wins.append(dict(language=lang, subset=label, first=row.first, second=row.second,
                                 wins=(d<0).sum(), ties=(d==0).sum(), blocks=len(rows), delta=d.mean()))
    df = pd.DataFrame(sensitivity)
    gains = df[df.subset=="all"].pivot(index="model", columns="language", values="gain").loc[trade.model]
    np.testing.assert_allclose(gains.fa, trade.persian_gain)
    np.testing.assert_allclose(-gains.en, trade.english_forgetting)
    np.testing.assert_allclose(100*gains.fa/gains.fa.iloc[0], trade.persian_gain_retained_pct)
    costs = -np.diff(gains.fa)
    benefits = np.diff(gains.en)
    thresholds = costs/(costs+benefits)
    pd.DataFrame({"first":NAMES[1:3], "second":NAMES[2:], "english_weight":thresholds}).to_csv(
        OUT/"switches.csv",index=False)
    df.to_csv(OUT/"sensitivity.csv", index=False)
    pd.DataFrame(wins).to_csv(OUT/"wins.csv", index=False)
    pd.DataFrame([(lang,i) for lang in flags for i in flags[lang]],
                 columns=["language","block"]).to_csv(OUT/"flagged.csv",index=False)
    print("All 12 paired intervals reproduced from article sums.")
    return paired, df, thresholds


if __name__ == "__main__":
    main()
