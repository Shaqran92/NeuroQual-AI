"""Compare blinded development ratings to prespecified proxy rules. No automatic tuning."""

from pathlib import Path
import csv
import sys
import numpy as np
from simulator import grade


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(folder, path):
    key = read(folder / "private_key.csv")
    by_code = {x["code"]: int(x["index"]) for x in key}
    ratings = read(path)
    labels = {x["code"]: x["rating"].strip().upper() for x in ratings}
    options = ("REJECT", "BORDERLINE", "GOOD")
    if (
        len(labels) != len(ratings)
        or labels.keys() != by_code.keys()
        or not set(labels.values()) <= set(options)
    ):
        raise ValueError(
            "Complete every code exactly once with GOOD, BORDERLINE or REJECT"
        )
    rows = {int(x["index"]): x for x in read(folder / "labels.csv")}
    if any(r["partition"] != "train" for r in rows.values()):
        raise ValueError("Development only")
    actual = np.array([labels[k] for k in by_code])
    data = [rows[i] for i in by_code.values()]
    results = []
    for kind in ("utility", "ssim", "severity"):
        for t in [None] if kind == "severity" else [0.70, 0.75, 0.80]:
            pred = np.array(
                [
                    ("GOOD", "BORDERLINE", "REJECT", "REJECT")[int(x["severity"])]
                    if t is None
                    else grade(float(x[kind]), t, 0.05)
                    for x in data
                ]
            )
            recalls = {
                k: float(np.mean(pred[actual == k] == k))
                if np.any(actual == k)
                else None
                for k in options
            }
            results.append(
                dict(
                    method=kind,
                    theta=t,
                    agreement=float(np.mean(actual == pred)),
                    **recalls,
                )
            )
    return results


if __name__ == "__main__":
    report = compare(Path(sys.argv[1]), sys.argv[2])
    writer = csv.DictWriter(sys.stdout, fieldnames=report[0])
    writer.writeheader()
    writer.writerows(report)
