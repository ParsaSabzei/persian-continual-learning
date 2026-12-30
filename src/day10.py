"""Day 10. Run a Persian pilot, verify the Fisher, then compare random and risk weights."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import transformers

from . import fisher
from .baseline import evaluate
from .day4 import run
from .engine import update
from .ewc import Anchor
from .models import build
from .replay import assemble, load_data, schedule
from .sources import STUDY, SOURCES, checksum

ROOT = Path("checkpoints/day10")
REFERENCE = Path("configs/day10_reference.json")
PILOT = 50
RANDOM_SEED = 1010
STRENGTH = 0.001
METHODS = ("random", "risk")


def assignments(indices, before, after):
    """Choose exactly 16 of 64. Break risk ties by the original training row ID."""
    ids = np.asarray(indices)
    a, b = np.asarray(before, float), np.asarray(after, float)
    if ids.shape != (64,) or len(set(indices)) != 64 or a.shape != ids.shape or b.shape != ids.shape:
        raise ValueError("Expected 64 distinct Fisher blocks with paired scores")
    if not np.isfinite([a, b]).all():
        raise ValueError("Non-finite English probe loss")
    risk = np.ones(64, dtype=int)
    random = np.ones(64, dtype=int)
    risk[np.lexsort((ids, -(b-a)))[:16]] = 3
    random[np.random.default_rng(RANDOM_SEED).choice(64, 16, replace=False)] = 3
    return [dict(block=int(ids[i]), base=float(a[i]), pilot=float(b[i]), delta=float(b[i]-a[i]),
                 risk=int(risk[i]), random=int(random[i])) for i in range(64)]


def base_model():
    torch.manual_seed(STUDY["seed"])
    model = build("base").cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def pilot(train, indices):
    """English is scored before and after the pilot. Only Persian supplies updates."""
    import bitsandbytes as bnb
    model = base_model()
    probes = train["en"][indices]
    device = next(model.parameters()).device
    before = evaluate(model, probes, device)["block_losses"]
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=STUDY["learning_rate"], weight_decay=0.01)
    for step, pairs in enumerate(schedule(0)[:PILOT], 1):
        loss, _ = update(model, opt, assemble(train, pairs), micro=1, bf16=True)
        if step % 10 == 0:
            print(f"Persian pilot {step}/{PILOT}   NLL {loss:.4f}", flush=True)
    del opt
    after = evaluate(model, probes, device)["block_losses"]
    return assignments(indices, before, after)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def compare_uniform(weights, raw, ref):
    """Check all 24 means. Also compare every entry if the old cache is present."""
    meta = ref["fisher"]
    means = []
    for i in range(len(meta["layer_means"])):
        group = [v for k, v in weights.items() if k.startswith(f"model.layers.{i}.")]
        means.append(sum(v.sum().item() for v in group) / sum(v.numel() for v in group))
    np.testing.assert_allclose([raw, *means], [meta["raw_mean"], *meta["layer_means"]],
                               rtol=1e-4, atol=0, err_msg="Uniform Fisher differs from Day 7")
    error = None
    if fisher.CACHE.exists():
        if checksum(fisher.CACHE) != ref["fisher_sha256"]:
            raise ValueError("The Day 7 Fisher file differs from the original run. Check its path.")
        old = torch.load(fisher.CACHE, weights_only=True, map_location="cpu", mmap=True)["weights"]
        if old.keys() != weights.keys():
            raise ValueError("Mismatched Fisher parameter names")
        diff2 = norm2 = 0.
        for name, v in weights.items():
            for new, prev in zip(v.flatten().split(2**20), old[name].flatten().split(2**20), strict=True):
                diff2 += (new.double()-prev).square().sum().item()
                norm2 += prev.double().square().sum().item()
        error = (diff2/norm2)**0.5
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError(f"Unexpected relative Fisher error {error}")
    print("Uniform Fisher verified.", "Layer means and raw mean only." if error is None
          else f"Relative tensor error {error:.3g}", flush=True)
    return dict(raw_mean=raw, layer_means=means, relative_l2_error=error)


def estimate_one(model, rows, factors):
    digest = hashlib.sha256()
    values = fisher.estimate(model, rows, STUDY["seed"], block_weights=factors, label_hash=digest)
    raw_mean = fisher.normalize(values)  # one common scale across all parameters
    return values, raw_mean, digest.hexdigest()


def prepare(train, ref):
    start = time.monotonic()
    indices = ref["fisher"]["config"]["indices"]
    rows = train["en"][indices]
    blocks = pilot(train, indices)
    release()  # pilot weights and Adam state are gone
    model = base_model()
    print("Reconstructing Day 7 uniform Fisher at the original base weights", flush=True)
    uniform, raw, digest = estimate_one(model, rows, np.ones(64))
    checks = compare_uniform(uniform, raw, ref)
    del uniform

    caches = {}
    for method in METHODS:
        print("Computing Fisher:", method, flush=True)
        factors = [b[method] for b in blocks]
        values, raw, labels = estimate_one(model, rows, factors)
        if labels != digest:
            raise ValueError("Sampled next tokens changed across Fisher estimates")
        path = ROOT / f"{method}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(weights=values, factors=factors, labels=labels, method=method), tmp)
        tmp.replace(path)
        caches[method] = dict(sha256=checksum(path), raw_mean=raw)
        del values

    plan = dict(reference=checksum(REFERENCE), pilot_steps=PILOT, random_seed=RANDOM_SEED,
                blocks=blocks, labels=digest, uniform=checks, caches=caches,
                overlap=sum(b["risk"] == b["random"] == 3 for b in blocks),
                seconds=time.monotonic()-start)
    temp = ROOT / "plan.tmp"
    temp.write_text(json.dumps(plan, indent=2, allow_nan=False)+"\n")
    temp.replace(ROOT / "plan.json")


def read_plan(ref):
    plan = json.loads((ROOT / "plan.json").read_text())
    rows = plan["blocks"]
    expected = assignments(ref["fisher"]["config"]["indices"], [b["base"] for b in rows],
                           [b["pilot"] for b in rows])
    if (rows != expected or plan["reference"] != checksum(REFERENCE)
            or plan["pilot_steps"] != PILOT or plan["random_seed"] != RANDOM_SEED):
        raise ValueError("The Day 10 plan changed. Keep the original plan with its checkpoints.")
    return plan


def train_method(method, ref, plan):
    def make_anchor(model, config):
        if config != ref["config"]:
            raise ValueError("Training settings differ from Day 7")
        path = ROOT / f"{method}.pt"
        if checksum(path) != plan["caches"][method]["sha256"]:
            raise ValueError(f"Fisher cache changed: {path}")
        saved = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if (saved["method"] != method or saved["labels"] != plan["labels"] or
                saved["factors"] != [b[method] for b in plan["blocks"]]):
            raise ValueError("Fisher assignment mismatch")
        config.update(method=method, strength=STRENGTH, plan_sha256=checksum(ROOT/"plan.json"),
                      fisher_sha256=plan["caches"][method]["sha256"])
        return Anchor(model, STRENGTH, saved["weights"])

    # Day 4 builds a fresh base, attaches this anchor, then restores only this run if interrupted.
    run(ROOT/method, rate=0, pilot=False, anchor_factory=make_anchor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["all", "prepare", *METHODS, "report"])
    stage = parser.parse_args().stage
    ref = json.loads(REFERENCE.read_text())
    if stage != "report":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SystemExit("Use your Day 7 CUDA environment on the RTX 4060.")
        import bitsandbytes as bnb
        torch.set_num_threads(4)
        cfg = ref["config"]
        installed = (str(torch.__version__), transformers.__version__, bnb.__version__)
        required = (cfg["torch"], cfg["transformers"], cfg["bnb"])
        if installed != required:
            raise SystemExit(f"Use the original torch, transformers and bitsandbytes: {required}. Found {installed}")
        if (checksum(Path("results/reference/manifest.json")) != cfg["data"]
                or SOURCES["model_revision"] != cfg["revision"]):
            raise ValueError("Expected the original project and data revision")
        ROOT.mkdir(parents=True, exist_ok=True)
        if not (ROOT/"plan.json").exists():
            if any((ROOT/m/"latest.pt").exists() for m in METHODS):
                raise ValueError("Restore the missing plan.json before resuming the old checkpoints")
            prepare(load_data()["train"], ref)
            release()
    plan = read_plan(ref)
    print(f"Day 10 plan ready. Shared high-weight blocks: {plan['overlap']}/16", flush=True)
    for method in METHODS:
        if stage in ("all", method):
            train_method(method, ref, plan)
            release()
    if stage in ("all", "report"):
        from .day10_report import report
        report(ROOT, ref, plan, checksum(ROOT/"plan.json"), STRENGTH)


if __name__ == "__main__":
    main()
