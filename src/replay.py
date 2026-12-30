"""Language replay is a schedule of references to packed Day 2 blocks."""
import json
import random
from pathlib import Path

import numpy as np

from .sources import PACKED, STUDY, SOURCES, checksum


def schedule(percent):
    """Return one list of (language, row) pairs per optimizer update."""
    if percent not in STUDY["english_percent"]:
        raise ValueError("Unsupported replay percentage")
    rng = random.Random(STUDY["seed"])
    batch = STUDY["sequences_per_update"]
    window = 5 * batch
    english, remainder = divmod(window * percent, 100)
    if remainder or STUDY["updates"] % 5:
        raise ValueError("Five-update windows must have exact language counts")
    cursor = {"fa": 0, "en": 0}
    steps = []
    for _ in range(STUDY["updates"] // 5):
        ranks = list(range(window))
        rng.shuffle(ranks)
        # Shared ranks make the 10% English slots a subset of the 20% slots.
        pairs = []
        for rank in ranks:
            lang = "en" if rank < english else "fa"
            pairs.append((lang, cursor[lang]))
            cursor[lang] += 1
        steps.extend(pairs[i:i+batch] for i in range(0, window, batch))
    return steps


def load_data():
    reference = json.loads(Path("results/reference/manifest.json").read_text())
    if reference["study"] != STUDY or reference["sources"] != SOURCES:
        raise ValueError("Expected the Day 2 study and data revisions")
    arrays = {}
    for split in ("train", "validation"):
        arrays[split] = {}
        for lang in ("fa", "en"):
            key = f"{lang}_{split}"
            file = PACKED / (key + ".npy")
            if checksum(file) != reference["splits"][key]["sha256"]:
                raise ValueError(f"{key} differs from the Day 2 reference")
            arrays[split][lang] = np.load(file, allow_pickle=False)
    return arrays


def assemble(pool, pairs):
    return np.stack([pool[lang][index] for lang, index in pairs])
