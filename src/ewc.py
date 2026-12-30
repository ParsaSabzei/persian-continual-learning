"""One anchored quadratic. EWC uses Fisher weights and L2 uses ones."""
import math
import torch

CHUNK = 2**20  # 4 MiB per FP32 slice


class Anchor:
    def __init__(self, model, strength, fisher=None):
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("Strength must be finite and nonnegative")
        # named_parameters counts the tied input/output matrix just once.
        self.base = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()}
        self.fisher = fisher
        self.strength = strength
        if fisher is not None and (fisher.keys() != self.base.keys() or any(
                fisher[n].shape != p.shape for n, p in self.base.items())):
            raise ValueError("Fisher and model must have the same parameter names and shapes")

    @torch.no_grad()
    def add_gradient(self, model):
        """Add λ W (θ − θ₀) after accumulation and before clipping. Log separate norms."""
        totals = torch.zeros(3, device=next(model.parameters()).device)
        for name, p in model.named_parameters():
            base = self.base[name].view(-1)
            weight = self.fisher[name].view(-1) if self.fisher is not None else None
            for start in range(0, p.numel(), CHUNK):
                s = slice(start, start + CHUNK)
                grad = p.grad.view(-1)[s]
                delta = p.view(-1)[s] - base[s].to(p.device)
                reg = self.strength * delta
                if weight is not None:
                    reg.mul_(weight[s].to(p.device))
                totals[0] += torch.dot(delta, reg) / 2
                totals[1] += torch.dot(grad, grad)
                totals[2] += torch.dot(reg, reg)
                grad.add_(reg)
        penalty, task2, reg2 = totals.tolist()
        if not all(map(math.isfinite, (penalty, task2, reg2))):
            raise FloatingPointError("Non-finite regularizer or gradient")
        self.stats = dict(penalty=penalty, task_norm=math.sqrt(task2), reg_norm=math.sqrt(reg2))


def prepare_anchor(model, english, method, strength, config):
    from .fisher import CACHE, load_or_estimate
    from .sources import checksum

    config.update(method=method, strength=strength)
    weights = None
    if method == "ewc":
        weights, meta = load_or_estimate(model, english)
        config.update(fisher=meta, fisher_sha256=checksum(CACHE))
        print(f"Fisher on {meta['contexts']} training prefixes, raw mean {meta['raw_mean']:.4g}")
    elif method != "l2":
        raise ValueError("Choose ewc or l2")
    return Anchor(model, strength, weights)
