"""Reconstruct probe geometry from the saved 24 Transformer block summaries."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/day6")
OUT = ROOT / "tables"


def alignment(a, b, c, r):
    # a and b are the squared FA and EN norms. c is the inner product.
    length2 = (1-r)**2*a + r*r*b + 2*r*(1-r)*c
    return ((1-r)*c + r*b) / np.sqrt(b*length2)


def geometry(runs):
    snapshots, layers = [], []
    for key, run in runs.items():
        rate = int(key)
        for step, raw in run["layers"].items():
            df = pd.DataFrame(raw)
            assert df.layer.tolist() == list(range(24))
            a, b, c = df.fa_norm**2, df.en_norm**2, df["dot"]
            A, B, C = a.sum(), b.sum(), c.sum()
            cos = alignment(A, B, C, 0)
            np.testing.assert_allclose(cos, run["global_diagnostics"][step]["cosine"], atol=1e-7)
            np.testing.assert_allclose(alignment(a,b,c,0), df.cosine, atol=1e-7)
            snapshots.append(dict(replay=rate, step=int(step), cosine=cos,
                                  mixed=alignment(A,B,C,rate/100),
                                  min_sgd_fraction=-C/(B-C) if C < 0 else 0,
                                  negative_layers=(c<0).sum(), mean_drift_pct=100*df.drift.mean()))
            df["replay"], df["step"] = rate, int(step)
            df["mixed"] = alignment(a,b,c,rate/100)
            df["without_layer"] = alignment(A-a,B-b,C-c,0)
            df["influence"] = cos - df.without_layer
            layers.append(df)
    return pd.DataFrame(snapshots), pd.concat(layers, ignore_index=True)


def inspect_block(runs):
    from .replay import schedule
    x = np.load("data/packed/fa_train.npy")
    eos = x == 151643
    index = json.loads(Path("data/packed/fa_articles.json").read_text())["train"]
    pages = np.repeat([row[0] for row in index], [row[2] for row in index]).reshape(x.shape)
    owner = pages[187]
    starts = np.r_[0, np.where(owner[1:] != owner[:-1])[0]+1]
    segments = [dict(page_id=owner[i], start=int(i), last=int(j-1), ends_eos=bool(eos[187,j-1]))
                for i,j in zip(starts, np.r_[starts[1:],512])]
    peaks = []
    for rate, run in runs.items():
        peak = max(run["updates"], key=lambda u: u["grad_norm"])
        batch = schedule(int(rate))[peak["step"]-1]
        ids = [lang+str(i) for lang,i in batch]
        assert ids == peak["reconstructed_blocks"]
        peaks.append(dict(replay=int(rate), step=peak["step"], norm=peak["grad_norm"], ids=ids))
    shared = set.intersection(*(set(p["ids"]) for p in peaks))
    result = dict(segments=segments, eos_positions=np.flatnonzero(eos[187]).tolist(),
                  four_eos_blocks=int((eos.sum(1)==4).sum()), starts_eos=np.flatnonzero(eos[:,0]).tolist(),
                  shared=sorted(shared), peaks=peaks)
    (OUT/"block187.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    runs = json.loads((ROOT/"history.json").read_text())["runs"]
    snapshots, layers = geometry(runs)
    validation = [dict(replay=int(rate), step=int(step), fa=row["fa"]["loss"], en=row["en"]["loss"])
                  for rate, run in runs.items() for step,row in run["validation"].items()]
    for name, table in [("validation",pd.DataFrame(validation)), ("global",snapshots), ("layers",layers)]:
        table.to_csv(OUT/(name+".csv"), index=False)
    return pd.DataFrame(validation), snapshots, layers, inspect_block(runs)


if __name__ == "__main__":
    main()
