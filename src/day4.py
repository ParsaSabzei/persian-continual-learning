"""One local RTX 4060. No arguments = a 20-update pilot. --replay = a full run."""
import argparse
import csv
import time
from statistics import median
from pathlib import Path

import torch
import transformers

from .diagnostics import diagnostic_data, measure
from .engine import restore, save, update, write_report
from .models import build
from .replay import assemble, load_data, schedule
from .sources import STUDY, SOURCES, checksum
from .train import validate


def export_layers(folder, report):
    with (folder / "layers.csv").open("w", newline="") as file:
        fields = ["step", "layer", "cosine", "fa_norm", "en_norm", "dot", "drift"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for step, rows in report["layers"].items():
            for row in rows:
                writer.writerow(dict(step=step, **row))


def peak():
    return round(torch.cuda.max_memory_reserved() / 2**30, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=int, choices=[0, 10, 20])
    args = parser.parse_args()
    pilot = args.replay is None
    rate = 10 if pilot else args.replay
    folder = Path("checkpoints/day4") / ("pilot" if pilot else f"replay{rate}")
    run(folder, rate, pilot)


def run(folder, rate, pilot, method=None, strength=None, *, anchor_factory=None):
    """Both days use exactly the same data, optimizer, measurements and checkpoints."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Training needs CUDA and BF16. Check your PyTorch installation.")
    import bitsandbytes as bnb

    steps = 20 if pilot else STUDY["updates"]
    probes = [0, steps] if pilot else STUDY["diagnostic_steps"]
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(STUDY["seed"])
    torch.set_num_threads(4)
    data = load_data()
    diagnostics = diagnostic_data()
    plan = schedule(rate)

    config = dict(model=STUDY["base_model"], revision=SOURCES["model_revision"],
                  data=checksum(Path("results/reference/manifest.json")), replay=rate,
                  steps=steps, probes=probes, torch=str(torch.__version__),
                  transformers=transformers.__version__, bnb=bnb.__version__,
                  optimizer="AdamW8bit", lr=STUDY["learning_rate"], weight_decay=0.01,
                  precision="bf16-mixed", micro=1, seed=STUDY["seed"])
    print(f"{folder} | {torch.cuda.get_device_name()} | {steps} updates", flush=True)
    model = build("base").cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Always build the anchor from the untouched checkpoint, even on resume.
    anchor = None
    if anchor_factory is not None:
        anchor = anchor_factory(model, config)
    elif method is not None:
        from .ewc import prepare_anchor
        anchor = prepare_anchor(model, data["train"]["en"], method, strength, config)
    # Share the CPU snapshot with the drift diagnostic.
    original = [{k: (anchor.base[f"model.layers.{i}.{k}"] if anchor else p.detach().cpu())
                 for k, p in block.named_parameters()}
                for i, block in enumerate(model.model.layers)]
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])

    if (folder / "latest.pt").exists():
        report = restore(folder, model, opt, config, device)
        export_layers(folder, report)
        print(f"Restored update {len(report['updates'])}", flush=True)
    else:
        report = dict(config=config, updates=[], validation={}, layers={}, measurements={})

    # Update zero measures the untouched model. Resuming skips completed work.
    first = len(report["updates"]) + 1 if report["validation"] else 0
    for step in range(first, steps+1):
        if step:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            batch = assemble(data["train"], plan[step-1])
            loss, norm = update(model, opt, batch, micro=1, bf16=True, anchor=anchor)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            row = dict(step=step, loss=loss, grad_norm=norm, seconds=elapsed,
                       english_blocks=sum(l == "en" for l, _ in plan[step-1]),
                       tokens_per_second=batch.size / elapsed, reserved_gib=peak(),
                       allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
            if anchor:
                row.update(anchor.stats, objective=loss + anchor.stats["penalty"])
                print(f"  penalty {row['penalty']:.3g}  grad norms "
                      f"task {row['task_norm']:.3g} reg {row['reg_norm']:.3g}", flush=True)
            report["updates"].append(row)
            print(f"{step:3}/{steps}  loss {loss:.4f}  {batch.size/elapsed:.0f} tokens/s"
                  f"  reserved {peak():.2f} GiB", flush=True)

        validate_now = step % STUDY["validation_every"] == 0 or step == steps
        if validate_now or step in probes:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            key = str(step)
            if validate_now:
                print(f"Validation at {step}", flush=True)
                report["validation"][key] = validate(model, data["validation"], device, 64)
            if step in probes:
                print(f"Measuring 24 layers at {step}", flush=True)
                report["layers"][key] = measure(model, diagnostics, original)
                export_layers(folder, report)
            report["measurements"][key] = dict(seconds=time.perf_counter()-start,
                                               reserved_gib=peak())
            print(f"Measurement peak reserved {peak():.2f} GiB", flush=True)
        if step and (validate_now or step in probes or (pilot and step == 10)):
            save(folder, model, opt, report, device)
        else:
            write_report(folder, report)
    if pilot:
        speed = median(r["tokens_per_second"] for r in report["updates"][5:])
        minutes = STUDY["updates"] * 4096 / speed / 60
        print(f"Median after warmup: {speed:.0f} tokens/s. One full run: {minutes:.0f} min "
              "of training alone, excluding validation, diagnostics and saving.")
    print(f"Complete. See {folder}/metrics.json and layers.csv.")


if __name__ == "__main__":
    main()
