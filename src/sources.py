"""Checked input files. Run modules from the project root."""
import hashlib
import json
import shutil
from pathlib import Path

import requests

STUDY = json.loads(Path("configs/study.json").read_text())
SOURCES = json.loads(Path("configs/sources.json").read_text())
RAW = Path("data/raw")
PACKED = Path("data/packed")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    path = RAW / name
    remote, expected = SOURCES["files"][name]
    if path.exists():
        if checksum(path) != expected:
            raise ValueError(f"Corrupt source: remove {path} and retry")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    model = name.startswith("model/")
    repo = STUDY["base_model"] if model else "datasets/" + STUDY["dataset"]
    revision = SOURCES["model_revision" if model else "dataset_revision"]
    part = path.with_suffix(".partial")
    # Some mirrors only serve main. Accept it only with an exact checksum match.
    for ref in (revision, "main"):
        url = f"https://huggingface.co/{repo}/resolve/{ref}/{remote}"
        print("Downloading", remote, flush=True)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                with part.open("wb") as out:
                    r.raw.decode_content = True
                    shutil.copyfileobj(r.raw, out, length=1024**2)
            if checksum(part) != expected:
                raise ValueError(f"Checksum mismatch: {remote}")
            part.replace(path)
            return path
        except (requests.RequestException, ValueError):
            if ref == "main":
                raise
