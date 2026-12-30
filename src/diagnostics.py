"""Measure language gradients and weight changes at a clean update boundary."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from .baseline import losses
from .sources import PACKED, checksum


def diagnostic_data():
    manifest = json.loads(Path("results/reference/manifest.json").read_text())
    data = {}
    for lang in ("fa", "en"):
        name = f"{lang}_diagnostic"
        path = PACKED / (name + ".npy")
        if checksum(path) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Changed diagnostic data: {name}")
        data[lang] = np.load(path, allow_pickle=False)
    return data


def accumulate(model, rows):
    """Gradient of the mean language loss. Only request Transformer-block gradients."""
    device = next(model.parameters()).device
    params = tuple(model.model.layers.parameters())
    model.zero_grad(set_to_none=True)
    for row in rows:
        ids = torch.as_tensor(row, device=device, dtype=torch.long)[None, :]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=ids, use_cache=False).logits
        loss = losses(logits, ids).mean() / len(rows)
        loss.backward(inputs=params)
        del loss, logits


def layer_stats(block, persian, original):
    # Summing tensor dot products equals one dot product on the flattened block.
    dot = fa2 = en2 = change2 = start2 = 0.0
    for name, p in block.named_parameters():
        fa = persian[name].flatten()
        en = p.grad.detach().cpu().flatten()
        start = original[name].float().flatten()
        diff = p.detach().cpu().flatten() - start
        dot += torch.dot(fa, en).item()
        fa2 += torch.dot(fa, fa).item()
        en2 += torch.dot(en, en).item()
        start2 += torch.dot(start, start).item()
        change2 += torch.dot(diff, diff).item()

    if not all(map(math.isfinite, (dot, fa2, en2, change2, start2))):
        raise FloatingPointError("Non-finite diagnostic")
    denom = math.sqrt(fa2 * en2)
    return dict(cosine=dot / denom if denom else None,
                fa_norm=math.sqrt(fa2), en_norm=math.sqrt(en2), dot=dot,
                drift=math.sqrt(change2 / start2) if start2 else None)


def measure(model, data, original):
    """Use only between optimizer updates. Never call step() or clip gradients here."""
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Finish the training update and clear gradients first")
    # Qwen2.5 Base has zero dropout. Training mode enables activation checkpointing.
    if model.config.attention_dropout != 0:
        raise ValueError("These probes assume Qwen's zero attention dropout")
    was_training = model.training
    model.train()
    try:
        layers = model.model.layers
        accumulate(model, data["fa"])
        fa = [{k: p.grad.detach().cpu() for k, p in block.named_parameters()}
              for block in layers]
        accumulate(model, data["en"])
        return [dict(layer=i, **layer_stats(block, fa[i], original[i]))
                for i, block in enumerate(layers)]
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
