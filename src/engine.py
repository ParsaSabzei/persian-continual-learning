"""One optimizer step and a checkpoint at an update boundary."""
import json
import os
import random

import torch

from .baseline import losses


def update(model, optimizer, blocks, micro, bf16, anchor=None):
    device = next(model.parameters()).device
    if micro < 1 or len(blocks) % micro:
        raise ValueError("Microbatch size must divide the effective batch size")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    ids = torch.as_tensor(blocks, device=device, dtype=torch.long)
    total = torch.zeros((), device=device)
    for part in ids.split(micro):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(input_ids=part, use_cache=False).logits
        # All examples have 511 targets. Weight by the fraction of this update.
        loss = losses(logits, part).mean() * (len(part) / len(ids))
        loss.backward()
        total += loss.detach()
        del loss, logits

    # Report the norm before clipping. Abort before updating on non-finite values.
    if not torch.isfinite(total).item():
        raise FloatingPointError("Non-finite training loss")
    if anchor is not None:
        anchor.add_gradient(model)  # once per update, after the last microbatch
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return total.item(), norm.item()


def write_report(folder, report):
    temp = folder / "metrics.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.replace(temp, folder / "metrics.json")


def save(folder, model, optimizer, report, device):
    # No gradients are pending at an optimizer boundary.
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 report=report, cpu_rng=torch.get_rng_state(), python_rng=random.getstate(),
                 cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
    temp = folder / "latest.tmp"
    torch.save(state, temp)
    os.replace(temp, folder / "latest.pt")
    write_report(folder, report)


def restore(folder, model, optimizer, config, device):
    state = torch.load(folder / "latest.pt", weights_only=True, map_location="cpu", mmap=True)
    report = state["report"]
    if report["config"] != config:
        raise ValueError("Resume requires identical settings, data, device type and versions")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    # A previous interruption may have left metrics newer than the checkpoint.
    write_report(folder, report)
    return report
