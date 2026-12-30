"""Paired article bootstrap for token-weighted NLL. No model or GPU required."""
import numpy as np


def target_articles(records, shape):
    """Match the target shift in baseline.losses, including block boundaries."""
    ids = [int(page) for page, _, size in records]
    lengths = [size for page, _, size in records]
    if len(set(ids)) != len(ids) or min(lengths) <= 0:
        raise ValueError("Invalid article index")
    owners = np.repeat(ids, lengths).reshape(shape)
    return owners[:, 1:]  # first position of EACH block has no prediction


def article_totals(losses, owners):
    """Input [models, blocks, targets]. Output [articles, models] loss sums."""
    if losses.shape[1:] != owners.shape or not np.isfinite(losses).all():
        raise ValueError("Non-finite or misaligned target losses")
    pages, index, counts = np.unique(owners.ravel(), return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(index, weights=x.ravel()) for x in losses])
    return pages, counts, sums


def resample(counts, sums, rng, draws=10_000):
    """One row per replicate. Every model sees the same sampled articles."""
    n = len(counts)
    sample = rng.integers(0, n, size=(draws, n))
    tokens = counts[sample].sum(axis=1)
    return sums[sample].sum(axis=1) / tokens[:, None]


def comparisons(names, counts, sums, seed):
    means = sums.sum(axis=0) / counts.sum()
    draws = resample(counts, sums, np.random.default_rng(seed))
    for a in range(1, len(names)):
        for b in range(a):
            delta = means[a] - means[b]
            lo, hi = np.quantile(draws[:, a] - draws[:, b], [0.025, 0.975])
            yield dict(first=names[a], second=names[b], delta_nll=delta,
                       low95=lo, high95=hi, ppl_change_pct=100*np.expm1(delta))
