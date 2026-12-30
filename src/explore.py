"""Small CPU lab. See tokenizer boundaries and inspect one training block."""
import numpy as np
from tokenizers import Tokenizer
from .sources import PACKED, fetch


def main():
    tokenizer = Tokenizer.from_file(str(fetch("model/tokenizer.json")))
    for lang, sentence in [("fa", "تهران پایتخت ایران است."),
                           ("en", "Tehran is the capital of Iran.")]:
        encoded = tokenizer.encode(sentence, add_special_tokens=False)
        print(f"\n{lang} | {len(encoded.ids)} tokens | {sentence}")
        print("IDs:", encoded.ids)
        print("Spans:", [sentence[a:b] for a, b in encoded.offsets])
        x = np.load(PACKED/f"{lang}_train.npy", mmap_mode="r")
        print(f"Training shape: {x.shape}. First 48 tokens decoded together:")
        print(tokenizer.decode(x[0, :48].tolist(), skip_special_tokens=False))
        print("First 6 inputs: ", x[0, :6])
        print("First 6 targets:", x[0, 1:7])


if __name__ == "__main__":
    main()
