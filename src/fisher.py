"""Estimate diagonal model Fisher at the English contexts of fixed training blocks."""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .sources import SOURCES, STUDY, PACKED, checksum

CACHE = Path("checkpoints/day7/fisher.pt")
COUNT = 64


@torch.no_grad()
def sample_labels(logits, rng):
    # Draw independently at every REAL prefix. Do not feed the draws back in.
    return torch.cat([torch.multinomial(part.float().softmax(-1), 1, generator=rng)
                      for part in logits.split(32)]).flatten()


def estimate(model, rows, seed, *, block_weights=None, label_hash=None):
    """One backward pass per sequence. Weights multiply the squared scores."""
    w = np.ones(len(rows)) if block_weights is None else np.asarray(block_weights, dtype=float)
    if w.shape != (len(rows),) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Expected one finite nonnegative weight per block and a positive sum")
    w = w / w.sum()
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    fisher = {name: torch.zeros_like(p, device="cpu") for name, p in model.named_parameters()}
    if model.config.attention_dropout != 0:
        raise ValueError("This estimator assumes Qwen’s zero attention dropout")
    was_training = model.training
    model.train()  # Qwen has zero dropout. This enables activation checkpointing.
    try:
        for i, row in enumerate(rows, 1):
            model.zero_grad(set_to_none=True)
            ids = torch.as_tensor(row, device=device, dtype=torch.long)[None, :]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, use_cache=False).logits[0, :-1]
            labels = sample_labels(logits, rng)
            if label_hash is not None:
                label_hash.update(labels.cpu().numpy().tobytes())
            # Independent, mean-zero scores cancel cross terms in expectation.
            loss = F.cross_entropy(logits.float(), labels, reduction="sum") / math.sqrt(len(labels))
            loss.backward()
            del logits, labels, loss
            for name, p in model.named_parameters():
                g = p.grad.detach().cpu()
                fisher[name].addcmul_(g, g, value=float(w[i-1]))
                p.grad = None
                del g
            if i == 1 or i % 8 == 0 or i == len(rows):
                print(f"Fisher {i}/{len(rows)}", flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    return fisher


def normalize(fisher):
    # One global constant preserves the relative importance of all parameters.
    total = sum(v.sum(dtype=torch.float64).item() for v in fisher.values())
    mean = total / sum(v.numel() for v in fisher.values())
    if not math.isfinite(mean) or mean <= 0:
        raise FloatingPointError("Invalid Fisher estimate")
    for v in fisher.values():
        v.div_(mean)
    return mean


def load_or_estimate(model, english, path=CACHE):
    seed = STUDY["seed"]
    indices = np.random.default_rng(seed).choice(len(english), COUNT, replace=False).tolist()
    config = dict(estimator="sampled-token-v1", indices=indices, seed=seed,
                  model=SOURCES["model_revision"], data=checksum(PACKED/"en_train.npy"),
                  torch=str(torch.__version__), device=next(model.parameters()).device.type)
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if saved["meta"]["config"] != config:
            raise ValueError(f"Different Fisher settings. Move {path} aside for a new experiment.")
        print(f"Reusing {path}", flush=True)
        return saved["weights"], saved["meta"]

    start = time.perf_counter()
    weights = estimate(model, english[indices], seed)
    raw_mean = normalize(weights)
    # Mean normalized importance per Transformer layer for comparison with drift.
    layer_means = []
    for i in range(len(model.model.layers)):
        group = [v for k, v in weights.items() if k.startswith(f"model.layers.{i}.")]
        layer_means.append(sum(v.sum().item() for v in group) / sum(v.numel() for v in group))
    meta = dict(config=config, raw_mean=raw_mean, layer_means=layer_means,
                seconds=time.perf_counter()-start,
                contexts=COUNT*(english.shape[1]-1))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(meta=meta, weights=weights), tmp)
    tmp.replace(path)
    return weights, meta
