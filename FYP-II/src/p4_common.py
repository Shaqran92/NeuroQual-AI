import os
from pathlib import Path
import csv
import hashlib
import collections

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "runs/phase4"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def plan():
    src = BASE / "manifests/slices.csv"
    if sha(src.read_bytes()) != (BASE / "reports/verified.sha256").read_text().strip():
        raise ValueError("Split changed")
    slices = collections.defaultdict(set)
    with src.open() as f:
        for r in csv.DictReader(f):
            slices[r["volume_id"], r["patient_key"], r["partition"]].add(
                int(r["source_slice_id"].split("/z")[1])
            )
    with (BASE / "manifests/volumes.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["requested"] = sorted(
            slices[r["volume_id"], r["patient_key"], r["partition"]]
        )
        if not r["requested"]:
            raise ValueError(r)
    return [r for r in rows if r["partition"] != "quarantine"]


def dest(r, kind="refs"):
    return OUT / kind / (r["volume_id"] + ".npz")


def store(r, x, seg=None):
    from skimage.transform import resize

    if not np.isfinite(x).all():
        raise ValueError("nonfinite")
    mask = x > 0
    valid = np.flatnonzero(mask.mean(axis=(0, 1)) >= 0.15).tolist()
    if len(valid) < len(r["requested"]):
        raise ValueError("not enough slices " + r["volume_id"])
    lo, hi = np.percentile(x[mask], [0.5, 99.5])
    if hi <= lo:
        raise ValueError("zero contrast")
    chosen = {}
    for j in sorted(r["requested"], key=lambda j: j not in valid):
        k = min(valid, key=lambda k: abs(k - j))
        valid.remove(k)
        chosen[j] = k
    indices = [chosen[j] for j in r["requested"]]

    def planes(a, label=False):
        return np.stack(
            [
                resize(
                    np.rot90(a[:, :, k]),
                    (128, 128),
                    order=0 if label else 1,
                    anti_aliasing=not label,
                    preserve_range=True,
                )
                for k in indices
            ]
        )

    refs = np.clip((planes(x) - lo) / (hi - lo), 0, 1).astype("f")
    masks = planes(mask, True)
    path = dest(r)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(
            f,
            images=refs,
            masks=masks,
            roi=planes(seg, True) if seg is not None else np.zeros_like(masks),
            indices=indices,
            limits=[lo, hi],
        )
    tmp.replace(path)
