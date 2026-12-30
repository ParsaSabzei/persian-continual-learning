"""Measure the untouched checkpoint. The test set stays sealed during development."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM

from .sources import PACKED, RAW, SOURCES, STUDY, checksum, fetch


def losses(logits, ids):
    # Logit t predicts token t+1. Never score the first token of a block.
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                           ids[:, 1:].reshape(-1), reduction="none").reshape(len(ids), -1)


@torch.inference_mode()
def evaluate(model, blocks, device):
    was_training = model.training
    model.eval()
    per_block = []
    start = time.monotonic()
    try:
        for i, block in enumerate(blocks, 1):
            ids = torch.as_tensor(block, device=device, dtype=torch.long)[None, :]
            logits = model(input_ids=ids, use_cache=False).logits
            per_block.append(losses(logits, ids).double().mean().item())
            del logits
            if i == 1 or i % 8 == 0:
                print(f"{i}/{len(blocks)} blocks, {time.monotonic()-start:.1f}s", flush=True)
    finally:
        model.train(was_training)
    # Equal-sized blocks, no padding, hence equal numbers of targets.
    nll = math.fsum(per_block) / len(blocks)
    return dict(loss=nll, perplexity=math.exp(nll), targets=len(blocks)*(blocks.shape[1]-1),
                block_losses=per_block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Only the first block per language")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    manifest = json.loads((PACKED/"manifest.json").read_text())
    if manifest["sources"] != SOURCES or manifest["study"] != STUDY:
        raise ValueError("Re-run python -m src.prepare for these settings")
    fetch("model/config.json")
    fetch("model/model.safetensors")
    model = AutoModelForCausalLM.from_pretrained(
        RAW/"model", local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa").to(args.device).eval()
    result = dict(model=STUDY["base_model"], revision=SOURCES["model_revision"],
                  parameters=model.num_parameters(), torch=torch.__version__,
                  transformers=transformers.__version__, device=args.device,
                  dtype="float32", step=0, smoke=args.smoke, validation={})
    for lang in ("fa", "en"):
        name = lang+"_validation"
        path = PACKED/(name+".npy")
        digest = checksum(path)
        if digest != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Damaged array: {path}")
        array = np.load(path, allow_pickle=False)
        metrics = evaluate(model, array[:1] if args.smoke else array, args.device)
        metrics["array_sha256"] = digest
        result["validation"][lang] = metrics
        print(lang, metrics["loss"], metrics["perplexity"], flush=True)
    output = Path("results") / ("smoke.json" if args.smoke else "baseline.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
