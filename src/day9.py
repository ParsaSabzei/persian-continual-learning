"""Day 9. Two read-only diagnostics, one GPU model, no optimizer or test examples."""
import argparse
import copy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from .analyze_results import save_csv
from .baseline import losses
from .day9_metrics import prediction_rows, restoration_rows
from .evaluate_test import REFERENCE, score
from .fisher import COUNT
from .models import build
from .replay import load_data
from .sources import SOURCES, STUDY, checksum

OUT = Path("results/day9")
RESTORE = {"none": (), "layer21": (21,), "layer2": (2,), "both": (2, 21),
           "layer3": (3,), "layer23": (23,)}
NEAR = 0.1  # fraction of the final displacement, not a training step


def checkpoint(name):
    day = "day4" if name == "replay0" else "day7"
    path = Path("checkpoints") / day / name / "latest.pt"
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    report = state["report"]
    config = report["config"]
    expected = dict(model=STUDY["base_model"], revision=SOURCES["model_revision"],
                    data=checksum(REFERENCE), steps=490, replay=0, seed=42, method=None)
    if day == "day7":
        method, _, strength = name.split("-")
        expected.update(method=method, strength=float(strength))
    if (any(config.get(k) != v for k, v in expected.items()) or
            len(report["updates"]) != 490 or report["updates"][-1]["step"] != 490):
        raise ValueError(f"Expected the completed {name} run in {path}")
    return state["model"], report["validation"]


def probe_ids(n):
    # Reproduce Day 7's Fisher sample, then draw from the remaining training rows.
    fisher = np.random.default_rng(STUDY["seed"]).choice(n, COUNT, replace=False)
    pool = np.setdiff1d(np.arange(n), fisher)
    return np.random.default_rng(9).choice(pool, 64, replace=False)


def selected(key, layers, down_only=False):
    return (any(key.startswith(f"model.layers.{i}.") for i in layers)
            and (not down_only or key.endswith(".mlp.down_proj.weight")))


def swap(original, donor, layers, down_only=False):
    """A shallow dictionary of tensor references. Neither checkpoint is edited."""
    return {k: donor[k] if selected(k, layers, down_only) else v for k, v in original.items()}


def nll(model, blocks):
    return score(model, blocks).mean(axis=1, dtype=np.float64)


def restoration(model, base, final, validation, logged):
    scores = {lang: {} for lang in validation}
    for case in ["base", *RESTORE]:
        print("Restoration:", case, flush=True)
        # Rebuild from final each time so previous swaps cannot carry over.
        weights = base if case == "base" else swap(final, base, RESTORE[case])
        model.load_state_dict(weights)
        for lang, blocks in validation.items():
            values = nll(model, blocks)
            if case in ("base", "none"):
                step = "0" if case == "base" else "490"
                np.testing.assert_allclose(values, logged[step][lang]["block_losses"],
                                           atol=5e-4, rtol=0, err_msg=f"Recheck {case} {lang}")
            scores[lang][case] = values
            print(f"  {lang} NLL {values.mean():.6f}", flush=True)

    summary, details, interactions = [], [], []
    for lang, values in scores.items():
        rows, interaction = restoration_rows(lang, values)
        summary.extend(rows)
        additive = values["layer2"] + values["layer21"] - values["none"]
        interactions.append(dict(language=lang, additive_nll=additive.mean(),
                                 joint_nll=values["both"].mean(), interaction=interaction.mean()))
        print(f"{lang} interaction {interaction.mean():+.6f}")
        for i, effect in enumerate(interaction):
            details.append(dict(language=lang, block=i, interaction=effect,
                                **{case: v[i] for case, v in values.items()}))
    return summary, details, interactions


@torch.no_grad()
def projections(model, final):
    """Sum g · (final − base) over unique parameters, including tied embeddings once."""
    parts = torch.zeros(4, device=next(model.parameters()).device)
    for name, p in model.named_parameters():
        dot = parts.new_zeros(())
        # Stream the large embedding matrix in slices instead of loading a second GPU model.
        for start in range(0, p.numel(), 2**20):
            ix = slice(start, start + 2**20)
            delta = final[name].view(-1)[ix].to(p.device) - p.view(-1)[ix]
            dot += torch.dot(p.grad.view(-1)[ix], delta)
        parts[0] += dot
        if selected(name, (2,)):
            parts[1] += dot
        if selected(name, (21,)):
            parts[2] += dot
        if selected(name, (2, 21), down_only=True):
            parts[3] += dot
    return parts.tolist()


def predict(model, final, blocks):
    """One fresh gradient per English block at the unchanged base model."""
    device = next(model.parameters()).device
    if model.config.attention_dropout != 0:
        raise ValueError("Day 9 assumes Qwen's zero attention dropout")
    model.zero_grad(set_to_none=True)
    model.train()  # activates gradient checkpointing, with no dropout or optimizer
    rows = []
    try:
        for i, block in enumerate(blocks, 1):
            ids = torch.as_tensor(block, device=device, dtype=torch.long)[None, :]
            logits = model(input_ids=ids, use_cache=False).logits
            loss = losses(logits, ids).mean()  # real next tokens, unlike sampled Fisher labels
            loss.backward()
            del logits, loss
            rows.append(projections(model, final))
            model.zero_grad(set_to_none=True)
            if i % 8 == 0:
                print(f"  English gradients {i}/{len(blocks)}", flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()
    full, layer2, layer21, down = np.asarray(rows).T
    return dict(full=full, near=NEAR*full, layer2=layer2, layer21=layer21,
                pair=layer2+layer21, down=down)


@torch.no_grad()
def move_partway(model, final):
    # Start at base. named_parameters() visits the tied matrix only once.
    for name, p in model.named_parameters():
        for start in range(0, p.numel(), 2**20):
            ix = slice(start, start + 2**20)
            p.view(-1)[ix].lerp_(final[name].view(-1)[ix].to(p.device), NEAR)


def prediction(model, base, final, name, blocks, ids):
    print("Gradient prediction:", name, flush=True)
    model.load_state_dict(base)
    baseline = nll(model, blocks)
    predicted = predict(model, final, blocks)
    move_partway(model, final)
    actual = {"near": nll(model, blocks) - baseline}
    # Here we transplant trained weights INTO base, the reverse of restoration.
    for case, weights in [("pair", swap(base, final, (2, 21))),
                          ("down", swap(base, final, (2, 21), down_only=True)),
                          ("full", final)]:
        model.load_state_dict(weights)
        actual[case] = nll(model, blocks) - baseline
    return prediction_rows(name, ids, baseline, predicted, actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="Also test predictions on EWC 0.001 and L2 0.01")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Run in your original CUDA environment on the laptop.")
    torch.set_num_threads(4)
    data = load_data()
    english = data["train"]["en"]
    ids = probe_ids(len(english))
    names = ["replay0"]
    if args.compare:
        names += ["ewc-full-0.001", "l2-full-0.01"]
    for name in names:
        checkpoint(name)  # check paths and run metadata before spending GPU time

    model = build("base")
    base = copy.deepcopy(model.state_dict())  # immutable CPU snapshot
    model.cuda().eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tables = {"prediction": [], "prediction_blocks": []}
    for name in names:
        final, logged = checkpoint(name)
        if name == "replay0":
            rows, blocks, interaction = restoration(model, base, final, data["validation"], logged)
            tables.update(restoration=rows, restoration_blocks=blocks, interaction=interaction)
        summary, details = prediction(model, base, final, name, english[ids], ids)
        for r in summary:
            print(f"  {r['predictor']:7} -> {r['target']:5}  agreement {r['agreement']:.1%}  "
                  f"majority {r['majority']:.1%}  MAE {r['mae']:.5f}  zero {r['zero_mae']:.5f}")
        tables["prediction"].extend(summary)
        tables["prediction_blocks"].extend(details)
        del final

    OUT.mkdir(exist_ok=True, parents=True)
    with ZipFile(OUT/"day9-results.zip", "w", ZIP_DEFLATED) as archive:
        for key, rows in tables.items():
            path = OUT / f"{key}.csv"
            save_csv(path, rows)
            archive.write(path, path.name)
    print("Share results/day9/day9-results.zip. No text, gradients or weights included.")


if __name__ == "__main__":
    main()
