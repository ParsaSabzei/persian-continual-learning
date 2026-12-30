# Data and model credits

The source texts are from Persian and English Wikipedia contributors, using the [Wikimedia dataset](https://huggingface.co/datasets/wikimedia/wikipedia), 1 November 2023 editions. The source dataset identifies [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The study filtered, trimmed, deduplicated and tokenized articles before packing. Running the local data audit produces article-level attribution. The repository contains measurements and identifiers and excludes raw article text and packed token arrays.

The base model is [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B). See [source revisions and checksums](../configs/sources.json) for exact versions. Model weights are excluded.

The [paper](../paper/report.pdf) cites the language adaptation and elastic weight consolidation studies that informed the experiments.
