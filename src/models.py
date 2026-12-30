"""Both modes use Qwen2 causal language modeling and the original token IDs."""
import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from .sources import RAW, fetch


def build(mode):
    if mode == "tiny":
        config = Qwen2Config(vocab_size=151936, hidden_size=64, intermediate_size=192,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, tie_word_embeddings=True,
                             eos_token_id=151643, bos_token_id=151643, use_cache=False)
        return Qwen2ForCausalLM(config)
    if mode != "base":
        raise ValueError("Use tiny or base")
    fetch("model/config.json")
    fetch("model/model.safetensors")
    return AutoModelForCausalLM.from_pretrained(
        RAW / "model", local_files_only=True, dtype=torch.float32, attn_implementation="sdpa")
