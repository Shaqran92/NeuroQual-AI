"""Only the regenerated allocation is used. Legacy severity labels are pilot-only."""

import csv
import hashlib
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]


def select(partition, *, binary=False):
    if partition not in (
        "train",
        "validation",
        "calibration",
        "test",
        "external_oasis",
    ):
        raise ValueError("Unsupported or reserved partition")
    path = BASE / "manifests/slices.csv"
    if (BASE / "reports/verified.sha256").read_text().strip() != hashlib.sha256(
        path.read_bytes()
    ).hexdigest():
        raise ValueError("Run tests/verify.py before use")
    with path.open(newline="") as f:
        rows = [
            x
            for x in csv.DictReader(f)
            if x["partition"] == partition
            and not x["duplicate_of"]
            and (not binary or x["severity"] != "1")
        ]
    if not rows:
        raise ValueError("No eligible rows")
    return rows


def load_image(row):
    import io

    data = (BASE.parent / row["image_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Image changed")
    return np.load(io.BytesIO(data), allow_pickle=False)
