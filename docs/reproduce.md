# Reproducing the study

## CPU analysis

Use the [README commands](../README.md) for the frozen study. The analysis verifies the original comparisons and writes tables to results/report. To regenerate two plots in specific formats, run

```bash
python -m analysis.plots --only gradients weighting --formats svg png pdf
```

| Report figure | Plot name | Data under results |
|---|---|---|
| 1 | replay_test | day5/article_sums.csv and report/test.csv |
| 2 | training | day6/history.json |
| 3 | curves | report/curves.csv |
| 4 | regularization | report/validation.csv |
| 5 | gradients | day6/tables/layers.csv |
| 6 | restore | day9/restoration.csv |
| 7 | projection | day9/prediction_blocks.csv |
| 8 | weighting | day10/paired.csv |
| 9 | boundaries | report/english.csv and eos.csv |

Numbers in file paths follow the order of experiments. The Day 7 log names ewc001, ewc003, l2_01 and l2_1 correspond to coefficients 0.001, 0.003, 0.01 and 0.1. In Day 10 tables, risk is vulnerability-weighted EWC, random is the random control, uniform is EWC at 0.001 and uniform003 is EWC at 0.003. The Day 8 evaluation script is retained for reference. The paper reports test scores for replay only.

The early validation score in Figure 9 comes from the actual VW-EWC trajectory. Training assignments came from a separate Persian-only pilot. The bundled EOS counts can be recomputed with `python -m analysis.prepare --packed data/packed` if the original packed streams are available.

## Optional training workflow

Use a separate working copy because training and evaluation scripts write to fixed paths. The original runs used Python 3.12, PyTorch 2.10.0+cu128, Transformers 4.57.3, bitsandbytes 0.51.0 and an RTX 4060 laptop. Install the matching CUDA PyTorch build first, then the training dependencies. Network access is required to fetch the [pinned model and Wikipedia data](../configs/sources.json).

```bash
python -m pip install -r requirements-train.txt
python -m src.prepare
python -m src.audit
python -m unittest discover -s tests
```

Some training tests use the original packed arrays. The reporting workflow is independent of them. The original experiment commands are listed below in execution order.

```bash
bash scripts/run_day4.sh
python -m src.evaluate_test
python -m src.day7 ewc --full --strength 0.001
python -m src.day7 ewc --full --strength 0.003
python -m src.day7 l2 --full --strength 0.01
python -m src.day7 l2 --full --strength 0.1
python -m src.day9 --compare
python -m src.day10
```

Full runs write checkpoints under checkpoints/. The controls check reference versions, sampled labels and Fisher statistics. Hardware and library differences can change exact results. The archived reporting inputs are fixed exports from the original runs. Training again does not automatically replace the archived logs used by the paper.
