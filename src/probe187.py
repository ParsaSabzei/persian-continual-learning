"""Optional, slow CPU experiment at Qwen's initial weights. Uses ~6 GB temporary disk."""
import json
import math
import tempfile
from pathlib import Path
import torch

from .baseline import losses
from .models import build
from .replay import load_data, schedule

OUT = Path("results/day6")


def gradient(model, block):
    model.zero_grad(set_to_none=True)
    ids = torch.tensor(block, dtype=torch.long)[None, :]
    logits = model(input_ids=ids, use_cache=False).logits
    loss = losses(logits, ids).mean()
    loss.backward()
    norm = math.sqrt(sum(p.grad.norm().item()**2 for p in model.parameters()))
    return dict(loss=loss.item(), norm=norm)


def run(folder):
    torch.set_num_threads(5)
    pool = load_data()["train"]
    runs = json.loads((OUT/"history.json").read_text())["runs"]
    peaks = {r: max(run["updates"], key=lambda u: u["grad_norm"]) for r, run in runs.items()}
    batches = {r: schedule(int(r))[u["step"]-1] for r, u in peaks.items()}
    candidate = ("fa", 187)
    assert set.intersection(*map(set, batches.values())) == {candidate}
    model = build("base").train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Hold the three sums on disk. A model parameter is counted only once, even if tied.
    sums = {r: torch.from_file(str(folder/r), shared=True, size=model.num_parameters())
            for r in batches}
    result = {"blocks": {}, "batches": {}}
    unique = set.union(*map(set, batches.values()))
    for key in sorted(unique - {candidate}) + [candidate]:
        lang, i = key
        stats = gradient(model, pool[lang][i])
        result["blocks"][lang+str(i)] = stats
        print(lang, i, stats, flush=True)
        for rate, batch in batches.items():
            if key not in batch:
                continue
            total = sums[rate]
            if key == candidate:
                without = total.norm().item()/7
            pos = 0
            for p in model.parameters():
                total[pos:pos+p.numel()].add_(p.grad.flatten())
                pos += p.numel()
            if key == candidate:
                result["batches"][rate] = dict(step=peaks[rate]["step"], with187=total.norm().item()/8,
                                              without187=without)
    # Change only the leading context token. Keep all 511 prediction targets identical.
    changed = pool["fa"][187].copy()
    assert changed[0] == 151643
    changed[0] = 198  # newline
    result["newline_first"] = gradient(model, changed)
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        result = run(Path(scratch))
        (OUT/"probe187.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(result["batches"],result["newline_first"])
