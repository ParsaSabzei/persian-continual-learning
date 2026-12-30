"""Build independent, deterministic article streams for a fixed compute budget."""
import hashlib
import json
import random

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .sources import PACKED, SOURCES, STUDY, checksum, fetch


def sample(path, seed):
    shard = pq.ParquetFile(path)
    rng = random.Random(seed)
    # Choose indices across the shard without loading all its text into RAM.
    selected = set(rng.sample(range(shard.metadata.num_rows), 20000))
    rows = []
    offset = 0
    for batch in shard.iter_batches(batch_size=2048, columns=["id", "text"]):
        take = [i for i in range(len(batch)) if offset+i in selected]
        rows.extend(batch.take(take).to_pylist())
        offset += len(batch)
    rng.shuffle(rows)
    return rows


def unique_articles(rows, seen):
    ids = set()
    for row in rows:
        text = row["text"].replace("\r\n", "\n").strip()
        if not 200 <= len(text) <= 8192 or row["id"] in ids:
            continue
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        ids.add(row["id"])
        yield row["id"], text, key


def split_for(key, seed):
    # Assign the entire article before encoding any tokens.
    bucket = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 88:
        return "validation"
    if bucket < 90:
        return "diagnostic"
    return "test"


def pack(rows, tokenizer, budgets, width, seed, seen):
    eos = tokenizer.token_to_id("<|endoftext|>")
    streams = {s: [] for s in budgets}
    articles = {s: [] for s in budgets}
    remaining = set(budgets)
    for ident, text, key in unique_articles(rows, seen):
        split = split_for(key, seed)
        if split not in remaining:
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False).ids + [eos]
        room = budgets[split] * width - len(streams[split])
        streams[split].extend(tokens[:room])
        articles[split].append([ident, key, min(room, len(tokens))])
        if len(tokens) >= room:
            remaining.remove(split)
        if not remaining:
            break
    if remaining:
        raise ValueError(f"Insufficient articles for {remaining}")
    return {s: np.asarray(v, dtype="<i4").reshape(-1, width)
            for s, v in streams.items()}, articles


def main():
    PACKED.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(fetch("model/tokenizer.json")))
    total = STUDY["updates"] * STUDY["sequences_per_update"]
    report = {"sources": SOURCES, "study": STUDY, "splits": {}}
    seen = set()
    for lang in ("fa", "en"):
        train = total if lang == "fa" else total * max(STUDY["english_percent"]) // 100
        budgets = dict(train=train, validation=64, diagnostic=8, test=128)
        rows = sample(fetch(lang+".parquet"), STUDY["seed"])
        arrays, articles = pack(rows, tokenizer, budgets, STUDY["sequence_length"],
                                STUDY["seed"], seen)
        for split, x in arrays.items():
            name = f"{lang}_{split}"
            path = PACKED / (name+".npy")
            np.save(path, x)
            report["splits"][name] = dict(blocks=len(x), articles=len(articles[split]),
                                          tokens=x.size, sha256=checksum(path))
            print(name, report["splits"][name], flush=True)
        (PACKED / f"{lang}_articles.json").write_text(json.dumps(articles))
    (PACKED / "manifest.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
