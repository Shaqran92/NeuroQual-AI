"""Verify completed runs and emit matched validation-only reports."""

import json
from p7_io import OUT, records, sha, read, save, table
from p7_ablation import align, summarize
import numpy as np


def run():
    val = records("validation")
    scores = {}
    records_done = []
    for file in sorted(OUT.glob("*/complete.json")):
        p = file.parent
        s = json.loads(file.read_text())
        if s["checkpoint"] != sha(p / "best.pt") or s["predictions"] != sha(
            p / "scores.csv"
        ):
            raise ValueError(p)
        scores[p.name] = align(p / "scores.csv", val)
        records_done.append(dict(model=p.name, **s))
    if not scores:
        raise ValueError("no completed runs")
    summarize(scores, val, "neural")
    results = read(OUT / "neural_metrics.csv")
    for row, s in zip(results, records_done):
        if abs(float(row["patient_balanced_accuracy"]) - s["pba"]) > 1e-9:
            raise ValueError("metrics disagreement")
    table(OUT / "verified_models.csv", records_done)
    for arch in ("mobile", "residual"):
        values = [r["pba"] for r in records_done if r["model"].startswith(arch)]
        if len(values) == 3:
            save(
                OUT / (arch + "_aggregate.json"),
                dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1))),
            )
    print("Verified", list(scores))


if __name__ == "__main__":
    run()
