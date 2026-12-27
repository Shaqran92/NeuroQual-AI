"""Image-only features and integrity checks for development cohorts."""

import os
import csv
import hashlib
import json
import time
import numpy as np
from phase4_dataset import rows, image, OUT as DATA

NAME = os.environ.get("ULF_PILOT", "phase5")
if NAME != "phase5" and not (NAME.startswith("phase5_") and NAME.isidentifier()):
    raise ValueError("Invalid run folder")
OUT = DATA.parent / NAME


def writable():
    if (OUT / "checksums.json").exists():
        raise FileExistsError("Frozen pilot. Set ULF_PILOT to a fresh phase5_ name.")
    OUT.mkdir(exist_ok=True)


NAMES = "mean std p10 p90 gradient_x gradient_y lap_var lap_abs fine_noise edge_fraction row_peak col_peak".split()
BORDER = ["border_mean", "border_std", "border_dx"]
META = (
    "partition patient_key volume_id source family severity index sha256 target".split()
)


def features(a):
    x = np.abs(np.diff(a, axis=1))
    y = np.abs(np.diff(a, axis=0))
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    edge = np.concatenate(
        (a[:6].ravel(), a[-6:].ravel(), a[6:-6, :6].ravel(), a[6:-6, -6:].ravel())
    )
    return [
        a.mean(),
        a.std(),
        *np.percentile(a, [10, 90]),
        x.mean(),
        y.mean(),
        lap.var(),
        np.abs(lap).mean(),
        np.abs(lap).clip(max=0.05).mean(),
        (x > 0.1).mean(),
        y.mean(axis=1).max(),
        x.mean(axis=0).max(),
        edge.mean(),
        edge.std(),
        np.abs(np.diff(edge)).mean(),
    ]


def extract():
    writable()
    start = time.perf_counter()
    seen = set()
    groups = set()
    results = {}
    summary = json.loads((DATA / "summary.json").read_text())
    for split in ["train", "validation"]:
        ids = set()
        n = 0
        positive = 0
        path = OUT / (split + ".csv")
        with path.with_suffix(".part").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(META + NAMES + BORDER)
            for r in rows(split):
                if r["sha256"] in seen or r["patient_key"] in groups:
                    raise ValueError("Overlap")
                seen.add(r["sha256"])
                ids.add(r["patient_key"])
                a = image(r)
                if (
                    a.shape != (128, 128)
                    or not np.isfinite(a).all()
                    or a.min() < 0
                    or a.max() > 1
                ):
                    raise ValueError("Invalid input")
                w.writerow([r[k] for k in META] + features(a))
                n += 1
                positive += r["target"]
                if n % 10000 == 0:
                    print(split, n, flush=True)
        expected = summary["partitions"][split]
        if (n, len(ids), positive) != (
            expected["binary_available"],
            expected["groups"],
            expected["REJECT"],
        ):
            raise ValueError("Coverage")
        groups.update(ids)
        path.with_suffix(".part").replace(path)
        results[split] = dict(
            rows=n,
            patients=len(ids),
            reject=positive,
            good=n - positive,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    results["seconds"] = time.perf_counter() - start
    results["index"] = json.loads((DATA / "verified.json").read_text())["index"]
    (OUT / "coverage.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    extract()
