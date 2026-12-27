"""Recompute metrics independently and fingerprint the final design, models and predictions."""

import csv
import hashlib
import json
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from collections import Counter
from p5_features import OUT, DATA

base = OUT.parents[1]


def read(file):
    with (OUT / file).open() as f:
        return list(csv.DictReader(f))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def verify():
    scores = read("validation_predictions.csv")
    train = read("train.csv")
    val = read("validation.csv")
    metrics = read("metrics.csv")
    assert (
        len(metrics) == 6 and len(scores) == len(val) == 12364 and len(train) == 53104
    )
    assert not {x["patient_key"] for x in train} & {x["patient_key"] for x in val}
    assert {x["sha256"] for x in scores} == {x["sha256"] for x in val}
    assert (
        digest(DATA / "index.csv")
        == json.loads((OUT / "coverage.json").read_text())["index"]
    )
    cnt = Counter(x["patient_key"] for x in scores)
    w = [1 / cnt[x["patient_key"]] for x in scores]
    y = [int(x["target"]) for x in scores]
    for r in metrics:
        p = [int(x[r["model"] + "_pred"]) for x in scores]
        np.testing.assert_allclose(
            balanced_accuracy_score(y, p, sample_weight=w),
            float(r["patient_balanced_accuracy"]),
            atol=1e-10,
        )
        np.testing.assert_array_equal(
            confusion_matrix(y, p).ravel(),
            [int(r[k]) for k in ("tn", "fp", "fn", "tp")],
        )
        assert sum(
            int(x["good"]) + int(x["reject"])
            for x in read("by_artifact.csv")
            if x["model"] == r["model"]
        ) == len(scores)
    paths = [
        base / "docs/phase5_design.md",
        base / "config/phase5.json",
        base / "src/phase4_dataset.py",
        base / "tests/test_p5.py",
        *sorted((base / "src").glob("p5_*.py")),
        *sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "checksums.json"),
    ]
    stamp = {p.relative_to(base).as_posix(): digest(p) for p in paths}
    lock = OUT / "checksums.json"
    if lock.exists():
        if stamp != json.loads(lock.read_text()):
            raise ValueError("Run changed. Compare against the preserved lock.")
    else:
        lock.write_text(json.dumps(stamp, indent=2))
    print(
        "Verified all 6 confusion matrices, weighted balanced accuracies, subgroup coverage, patient separation and input digest."
    )


if __name__ == "__main__":
    verify()
