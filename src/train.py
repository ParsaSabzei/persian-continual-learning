"""Day 3. Default to an inexpensive five-update rehearsal."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import transformers

from .baseline import evaluate
from .engine import restore, save, update, write_report
from .models import build
from .replay import assemble, load_data, schedule
from .sources import STUDY, SOURCES, checksum


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["tiny", "base"], default="tiny")
    p.add_argument("--replay", type=int, choices=[0, 10, 20], default=10)
    p.add_argument("--steps", type=int, default=5, help="Total updates, including resumed ones")
    p.add_argument("--micro", type=int, choices=[1, 2, 4, 8], default=1)
    p.add_argument("--out", type=Path, default=Path("checkpoints/day3"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, help="Save and pause after this absolute update")
    p.add_argument("--device", choices=["cpu", "cuda"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp32", action="store_true", help="Disable CUDA BF16 autocast")
    a = p.parse_args()
    if not 1 <= a.steps <= STUDY["updates"] or a.steps % 5:
        p.error("Use a multiple of five between 5 and 490 so the ratio is exact")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("Pause step must be inside the run")
    return a


def validate(model, data, device, count):
    scores = {}
    for lang in ("fa", "en"):
        scores[lang] = evaluate(model, data[lang][:count], device)
        print(f"{lang} validation loss {scores[lang]['loss']:.6f}", flush=True)
    return scores


def main():
    a = options()
    folder = a.out
    if a.resume:
        if not (folder / "latest.pt").is_file():
            raise SystemExit("No latest.pt found in --out")
    elif folder.exists() and any(folder.iterdir()):
        raise SystemExit("Choose an empty --out or use --resume")
    folder.mkdir(parents=True, exist_ok=True)

    device = torch.device(a.device)
    bf16 = device.type == "cuda" and not a.fp32
    if bf16 and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 unavailable. Use --fp32.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    random.seed(STUDY["seed"])
    torch.manual_seed(STUDY["seed"])
    data = load_data()
    plan = schedule(a.replay)
    val_count = 1 if a.model == "tiny" else len(data["validation"]["fa"])
    config = dict(model=a.model, replay=a.replay, steps=a.steps, micro=a.micro,
                  device=a.device, train_precision="bf16-mixed" if bf16 else "float32",
                  validation_blocks_per_language=val_count, study=STUDY,
                  manifest_sha256=checksum(Path("results/reference/manifest.json")),
                  base_revision=SOURCES["model_revision"] if a.model == "base" else None,
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  weight_decay=0.01, max_grad_norm=1.0, learning_rate=STUDY["learning_rate"])
    model = build(a.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], foreach=False)
    print(json.dumps(config), flush=True)
    if a.resume:
        report = restore(folder, model, optimizer, config, device)
    else:
        report = dict(config=config, parameters=model.num_parameters(), updates=[],
                      hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                      validation={"0": validate(model, data["validation"], device, val_count)})
        write_report(folder, report)

    done = len(report["updates"])
    end = a.stop_after or a.steps
    if done >= end:
        print(f"Already at update {done}")
        return
    for step in range(done + 1, end + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        pairs = plan[step-1]
        blocks = assemble(data["train"], pairs)
        loss, norm = update(model, optimizer, blocks, a.micro, bf16)
        peak = None
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
        seconds = time.perf_counter() - start
        row = dict(step=step, loss=loss, grad_norm=norm, english_blocks=sum(
            lang == "en" for lang, _ in pairs), input_tokens=blocks.size,
            seconds=seconds, tokens_per_second=blocks.size / seconds, peak_allocated_gib=peak)
        report["updates"].append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        if step % STUDY["validation_every"] == 0 or step == a.steps:
            report["validation"][str(step)] = validate(model, data["validation"], device, val_count)
        if step % STUDY["validation_every"] == 0 or step == end:
            save(folder, model, optimizer, report, device)
        else:
            write_report(folder, report)


if __name__ == "__main__":
    main()
