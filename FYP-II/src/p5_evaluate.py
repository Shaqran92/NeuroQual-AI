"""Join by content hash, bootstrap whole groups and retain failure denominators."""

from p5_features import writable, OUT
from pathlib import Path
from p5_stats import draws_for, report
import numpy as np
import json
import csv


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def align(filename, keys):
    rows = read(filename)
    mapped = {r["sha256"]: r for r in rows}
    if len(rows) != len(keys) or set(mapped) != set(keys):
        raise ValueError("Misaligned prediction IDs")
    return {
        k: np.array([float(mapped[h][k]) for h in keys])
        for k in rows[0]
        if k != "sha256"
    }


def main():
    writable()
    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "config/phase5.json").read_text()
    )
    val = read("validation.csv")
    keys = [r["sha256"] for r in val]
    scores = align("classical_scores.csv", keys)
    scores["compact_epoch1"] = align("cnn_scores.csv", keys)["score"]
    cut = json.loads((OUT / "classical.json").read_text())["threshold"]
    y = np.array([int(r["target"]) for r in val])
    groups = np.array([r["patient_key"] for r in val])
    draws = draws_for(groups, cfg["bootstrap"]["seed"], cfg["bootstrap"]["replicates"])
    meta = [
        {
            k: x[k]
            for k in [
                "patient_key",
                "volume_id",
                "source",
                "family",
                "severity",
                "index",
                "sha256",
                "target",
            ]
        }
        for x in val
    ]
    summary = []
    boots = {}
    by = []
    diff = []
    strata = sorted({(r["family"], r["severity"]) for r in val})
    for model, score in scores.items():
        if not np.isfinite(score).all():
            raise ValueError(model)
        threshold = cut if model == "laplacian" else cfg["default_threshold"]
        pred = (score >= threshold).astype(int)
        for r, s, p in zip(meta, score, pred):
            r[model + "_score"] = s
            r[model + "_pred"] = p
        metrics, boots[model] = report(y, score, pred, groups, draws)
        summary.append(dict(model=model, threshold=threshold, **metrics))
        for family, level in strata:
            m = np.array(
                [x["family"] == family and x["severity"] == level for x in val]
            )
            neg = m & (y == 0)
            pos = m & (y == 1)
            by.append(
                dict(
                    model=model,
                    family=family,
                    severity=level,
                    good=neg.sum(),
                    reject=pos.sum(),
                    missed_rejects=(1 - pred[pos]).sum(),
                    false_rejects=pred[neg].sum(),
                    reject_recall=pred[pos].mean() if pos.any() else "",
                    specificity=(1 - pred[neg]).mean() if neg.any() else "",
                )
            )
    for name, b in boots.items():
        if name == "forest":
            continue
        lo, hi = np.quantile(boots["forest"] - b, [0.025, 0.975])
        d = {r["model"]: r["patient_balanced_accuracy"] for r in summary}
        diff.append(
            dict(
                comparison="forest minus " + name,
                difference=d["forest"] - d[name],
                lower=lo,
                upper=hi,
            )
        )
    write("validation_predictions.csv", meta)
    write("metrics.csv", summary)
    write("by_artifact.csv", by)
    write("paired_differences.csv", diff)
    for r in summary:
        print(r["model"], r["patient_balanced_accuracy"])


if __name__ == "__main__":
    main()
