"""One real FP32 training block. No optimizer, parameter update or checkpoint."""
import json
import torch

from .baseline import losses
from .models import build
from .replay import load_data


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    block = load_data()["train"]["fa"][:1]
    ids = torch.tensor(block, dtype=torch.long)
    model = build("base").train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    logits = model(input_ids=ids, use_cache=False).logits
    loss = losses(logits, ids).mean()
    loss.backward()
    if any(p.grad is None for p in model.parameters()):
        raise RuntimeError("Missing gradient")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"),
                                          error_if_nonfinite=True)
    print(json.dumps(dict(model="Qwen/Qwen2.5-0.5B", parameters=model.num_parameters(),
                          device="cpu", torch=str(torch.__version__), input_tokens=ids.numel(),
                          targets=ids.numel()-1, loss=loss.item(), gradient_norm=norm.item(),
                          optimizer_updates=0), indent=2))


if __name__ == "__main__":
    main()
