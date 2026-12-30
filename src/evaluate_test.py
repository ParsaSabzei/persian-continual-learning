"""Run once from the Day 4 repository root with python -m src.evaluate_test."""
import json
from pathlib import Path

import numpy as np
import torch

from .baseline import losses
from .bootstrap import target_articles
from .models import build
from .overlap import count_overlap
from .sources import PACKED, SOURCES, STUDY, checksum

ROOT = Path("checkpoints/day4")
REFERENCE = Path("results/reference/manifest.json")
OUT = Path("results/day5")


def final_weights(rate):
    # Memory mapping lets us read model tensors without moving AdamW state to VRAM.
    path = ROOT / f"replay{rate}" / "latest.pt"
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    report = state["report"]
    config = report["config"]
    expected = dict(model=STUDY["base_model"], revision=SOURCES["model_revision"],
                    data=checksum(REFERENCE), replay=rate, seed=42, steps=490)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path}: wrong model, revision, data, replay, seed or budget")
    if len(report["updates"]) != 490 or report["updates"][-1]["step"] != 490:
        raise ValueError(f"{path}: training has not reached step 490")
    return state["model"]


def load_test_data(lang):
    meta = json.loads(REFERENCE.read_text())["splits"]
    for split in ("train", "test"):
        key = f"{lang}_{split}"
        if checksum(PACKED / f"{key}.npy") != meta[key]["sha256"]:
            raise ValueError(f"{key} does not match the Day 2 arrays")
    blocks = np.load(PACKED / f"{lang}_test.npy")
    records = json.loads((PACKED / f"{lang}_articles.json").read_text())["test"]
    ends = np.cumsum([r[2] for r in records])[:-1]
    if (len(records) != meta[f"{lang}_test"]["articles"]
            or not np.all(blocks.ravel()[ends-1] == 151643)):
        raise ValueError("Check article counts and EOS boundaries")
    owners = target_articles(records, blocks.shape)
    overlap = count_overlap(np.load(PACKED / f"{lang}_train.npy"), blocks)
    return blocks, owners, overlap


@torch.inference_mode()
def score(model, blocks):
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for i, block in enumerate(blocks, 1):
        ids = torch.as_tensor(block, dtype=torch.long, device=device)[None, :]
        logits = model(input_ids=ids, use_cache=False).logits
        rows.append(losses(logits, ids)[0].cpu().numpy())
        del logits
        if i % 32 == 0:
            print(f"  {i}/{len(blocks)} blocks", flush=True)
    result = np.stack(rows)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite test loss")
    return result


def main():
    from .analyze_results import analyze
    if (OUT / "targets.npz").exists():
        print("Reusing saved scores. No model evaluation needed.")
        analyze(OUT)
        return
    rates = (0, 10, 20)
    missing = [ROOT / f"replay{r}" / "latest.pt" for r in rates
               if not (ROOT / f"replay{r}" / "latest.pt").is_file()]
    if missing:
        raise SystemExit("Missing final checkpoints:\n" + "\n".join(map(str, missing)))
    for rate in rates:
        final_weights(rate)  # check all three BEFORE scoring any model

    data = {lang: load_test_data(lang) for lang in ("fa", "en")}
    model = build("base").cuda().eval()  # one FP32 model on the laptop
    scores = {"fa": [], "en": []}
    for rate in (None, *rates):
        if rate is not None:
            model.load_state_dict(final_weights(rate), strict=True)
        for lang in data:
            print("Base" if rate is None else f"Replay {rate}%", lang, flush=True)
            scores[lang].append(score(model, data[lang][0]))

    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {"models": np.array(["base", "replay0", "replay10", "replay20"])}
    for lang, (_, owners, overlap) in data.items():
        arrays[lang] = np.stack(scores[lang])
        arrays[lang+"_owners"] = owners
        arrays[lang+"_flagged"] = np.asarray(overlap["affected_blocks"], dtype=int)
        arrays[lang+"_matches"] = overlap["matches"]
    np.savez_compressed(OUT / "temp.npz", **arrays)
    (OUT / "temp.npz").replace(OUT / "targets.npz")
    analyze(OUT)


if __name__ == "__main__":
    main()
