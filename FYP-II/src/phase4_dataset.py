"""Read only verified phase 4 outputs. Images are normalized float32 tensors without channel axis."""

from pathlib import Path
from functools import lru_cache
import numpy as np
import csv
import json
import hashlib

OUT = Path(__file__).resolve().parents[1] / "runs/phase4"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(partition, binary=True):
    if partition not in (
        "train",
        "validation",
        "calibration",
        "test",
        "external_oasis",
    ):
        raise ValueError("Partition is unavailable or reserved")
    stamp = json.loads((OUT / "verified.json").read_text())
    index = OUT / "index.csv"
    if digest(index.read_bytes()) != stamp["index"]:
        raise ValueError("Reverify phase 4")
    with index.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["partition"] != partition or r["review_hold"] == "1":
                continue
            r["target"] = {"GOOD": 0, "REJECT": 1, "BORDERLINE": None}[r["proxy_label"]]
            if not binary or r["target"] is not None:
                yield r


@lru_cache(maxsize=3)
def _load(volume):
    if Path(volume).name != volume:
        raise ValueError("Invalid volume")
    with np.load(OUT / "shards" / (volume + ".npz")) as z:
        return z["images"]


def image(row):
    arr = _load(row["volume_id"])[int(row["index"])]
    if digest(arr.tobytes()) != row["sha256"]:
        raise ValueError("Invalid image")
    return arr.astype("f") / np.float32(65535)
