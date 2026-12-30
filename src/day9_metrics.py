"""Small, paired summaries for the two Day 9 experiments. All changes are in nats."""
import numpy as np


def restoration_rows(language, scores):
    """Compare every intervention with the same untouched Persian-only model."""
    interaction = scores["both"] - scores["layer2"] - scores["layer21"] + scores["none"]
    rows = []
    for case, values in scores.items():
        delta = values - scores["none"]
        rows.append(dict(language=language, case=case, nll=values.mean(),
                         delta_vs_none=delta.mean(), delta_vs_base=(values-scores["base"]).mean(),
                         better_than_none=int((delta < 0).sum()), blocks=len(delta)))
    return rows, interaction


def prediction_stats(predicted, actual):
    """Positive = degradation. A zero prediction means no alarm."""
    x, y = np.asarray(predicted), np.asarray(actual)
    if x.shape != y.shape or x.ndim != 1 or not np.isfinite([x, y]).all():
        raise ValueError("Check paired English predictions and observations")
    alarm, harm = x > 0, y > 0
    recall = alarm[harm].mean() if harm.any() else None
    specificity = (~alarm[~harm]).mean() if (~harm).any() else None
    both_classes = recall is not None and specificity is not None
    return dict(blocks=len(y), harmed=int(harm.sum()), alarms=int(alarm.sum()),
                pearson=np.corrcoef(x, y)[0, 1] if np.ptp(x) and np.ptp(y) else None,
                agreement=(alarm == harm).mean(), majority=max(harm.mean(), 1-harm.mean()),
                recall=recall, specificity=specificity,
                balanced_accuracy=(recall+specificity)/2 if both_classes else None,
                predicted_mean=x.mean(), actual_mean=y.mean(),
                mae=np.abs(x-y).mean(), zero_mae=np.abs(y).mean())


def prediction_rows(name, block_ids, baseline, predicted, actual):
    # First check the Taylor approximation on the movement it describes.
    # Then ask if a cheaper subset can warn us about the whole model.
    tests = [("full", "full"), ("near", "near"), ("pair", "pair"), ("down", "down"),
             ("layer2", "full"), ("layer21", "full"), ("pair", "full"), ("down", "full")]
    summary = [dict(model=name, predictor=p, target=t, **prediction_stats(predicted[p], actual[t]))
               for p, t in tests]
    details = [dict(model=name, block=int(block), base_nll=baseline[i],
                    **{"pred_"+k: v[i] for k, v in predicted.items()},
                    **{"actual_"+k: v[i] for k, v in actual.items()})
               for i, block in enumerate(block_ids)]
    return summary, details
