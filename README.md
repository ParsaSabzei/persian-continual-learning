# English retention during Persian continued pretraining

[**Read the paper (PDF, 8 pages)**](paper/report.pdf) · [LaTeX source](paper/main.tex) · [Test results](results/report/test.csv) · [Reproduction guide](docs/reproduce.md)

How much Persian adaptation does a small language model give up to retain English? I compared three English replay rates while training all parameters of Qwen2.5-0.5B on a laptop RTX 4060. Every run used 2,007,040 input tokens, so each English block replaced a Persian block.

**With 10% English replay, Persian test perplexity fell 35.68% and English test perplexity fell 6.05% relative to the base model.** This retained 95.28% of the Persian-only improvement in negative log-likelihood (NLL).

![Test perplexity versus base on Persian and English Wikipedia. Persian-only training increased English perplexity by 1.69%. Both replay rates improved it.](figures/replay_test.png)

| English replay | Persian test perplexity | English test perplexity | Persian NLL gain retained |
|---|---:|---:|---:|
| Base model | 10.599 | 14.305 | — |
| 0% | **6.670** | 14.546 | 100.00% |
| 10% | 6.817 | 13.440 | 95.28% |
| 20% | 6.904 | **13.166** | 92.55% |

Lower perplexity is better. Among the three rates, 10% preserved the most Persian gain while improving English. The study does not identify a minimum effective replay rate.

## Can we protect English without replaying it during training?

I kept all optimizer batches in Persian and compared L2 with elastic weight consolidation (EWC). EWC estimates parameter sensitivity using English training prefixes. These follow-up experiments use **validation data**.

- [Uniform EWC](results/report/validation.csv) at λ = 0.001 retained 99.84% of the Persian-only validation gain. Mean English loss fell slightly below base, yet 29 of 64 English blocks got worse.
- [Restoring layer 21](results/day9/restoration.csv) in the Persian-only checkpoint lowered English loss on 63 of 64 blocks and recovered 30.2% of its average English loss increase. Persian loss rose by 0.00602 nats per target.
- [Vulnerability-weighted EWC](src/day10.py) tripled the Fisher contribution of the quarter of training blocks with the largest early loss changes. It performed slightly worse on English than uniform EWC and showed no clear advantage over random weighting.

![Paired validation comparisons of vulnerability-weighted EWC with uniform and random controls](figures/weighting.png)

**Why the negative result matters.** Early loss changes ranked eventual English regressions well (validation AUROC 0.959), but had little rank correlation with additional deterioration after step 50 (Spearman ρ = 0.049). The early score is already part of the final change. [See the paired analysis](results/day10/paired.csv) and [article-boundary diagnostic](paper/figures/boundaries.pdf).

## Verify the results on CPU

From the repository root with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m analysis.prepare
python -m analysis.check
python -m analysis.plots --formats png
```

The included measurements support all nine figures without model weights, raw articles or a GPU. [Build the paper](paper/README.md) or [inspect the full training setup](docs/reproduce.md).

## Code and evidence

| Question | Implementation | Evidence |
|---|---|---|
| How were the two languages mixed? | [Replay schedule](src/replay.py) and [training loop](src/day4.py) | [Validation curves](paper/figures/curves.pdf) |
| How was uncertainty measured? | [Paired article bootstrap](src/bootstrap.py) | [Article loss sums](results/day5/article_sums.csv) |
| What did regularization change? | [Fisher estimate](src/fisher.py) and [penalty](src/ewc.py) | [Method comparison](paper/figures/regularization.pdf) |
| Where did gradients disagree? | [Diagnostics](src/diagnostics.py) and [layer swaps](src/day9.py) | [24-layer heatmap](paper/figures/gradients.pdf) |
| Did the pilot identify useful examples? | [Assignment and controls](src/day10.py) | [Training pilot](results/day10/pilot.csv) and [validation blocks](results/day10/validation_blocks.csv) |

## Scope

All runs used seed 42. The replay test used 107 Persian and 110 English Wikipedia articles with 10,000 paired article-bootstrap draws per language. The weighting comparisons used 30,000 draws of adjacent four-block groups. The intervals measure sampling uncertainty for these checkpoints. Performance on downstream tasks and variation across training seeds remain open.

Article splits were disjoint, but short spans repeated. Excluding blocks with exact 32-token training matches preserved the replay ordering and reduced the Persian-only test gain from 0.463 to 0.316 nats. [Sensitivity analysis](results/day6/tables/sensitivity.csv) · [Data credits](docs/data-attribution.md)

**Parsa Sabzei** · Independent research · December 2026
