"""Rank the 24 layers. Correlations here describe one training seed."""
import pandas as pd
from .gradient_analysis import OUT


def spearman(x, y):
    return x.rank().corr(y.rank())


def main(layers=None):
    if layers is None:
        layers = pd.read_csv(OUT/"layers.csv")
    associations = []
    for rate, rows in layers.groupby("replay"):
        init = rows[rows.step==0].set_index("layer")
        drift = rows[rows.step==490].set_index("layer").drift
        conflict = -rows.groupby("layer").cosine.mean()
        associations.append(dict(replay=rate, initial_conflict=spearman(-init.cosine,drift),
                                 mean_conflict=spearman(conflict,drift),
                                 initial_fa_norm=spearman(init.fa_norm,drift),
                                 depth=spearman(drift.index.to_series(),drift)))
    final = layers[layers.step==490].pivot(index="layer",columns="replay",values="drift")
    final.rank().corr().to_csv(OUT/"drift_agreement.csv")
    pd.DataFrame(associations).to_csv(OUT/"drift_associations.csv",index=False)


if __name__ == "__main__":
    main()
