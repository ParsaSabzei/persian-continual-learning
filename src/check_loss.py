"""Cross-check our explicit next-token shift against the model's built-in loss."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM

from .baseline import losses
from .sources import PACKED, RAW, fetch


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    fetch("model/config.json")
    fetch("model/model.safetensors")
    model = AutoModelForCausalLM.from_pretrained(
        RAW/"model", local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa").eval()
    for lang in ("fa", "en"):
        ids = torch.from_numpy(np.load(PACKED/f"{lang}_validation.npy")[:1]).long()
        out = model(input_ids=ids, labels=ids, use_cache=False)
        manual = losses(out.logits, ids).double().mean()
        print(f"{lang} explicit={manual.item():.8f} built-in={out.loss.item():.8f}")
        torch.testing.assert_close(manual, out.loss.double(), atol=1e-5, rtol=0)
        del out


if __name__ == "__main__":
    main()
