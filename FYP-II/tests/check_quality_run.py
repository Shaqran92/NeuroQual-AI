"""Verify paired arrays and summarize diagnostic behavior without changing run files."""

from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
import numpy as np

base = Path(__file__).resolve().parents[1] / "runs"
folder = base / "phase3_v2_2"
with (folder / "labels.csv").open() as f:
    rows = list(csv.DictReader(f))
a = np.load(folder / "images.npy")
np.testing.assert_array_equal(a[:300], np.load(base / "phase3/images.npy"))
np.testing.assert_array_equal(a, np.load(base / "phase3_v2/images.npy"))
assert len(rows) == len(a) == 600
assert all(
    r["sha256"] == hashlib.sha256(x.tobytes()).hexdigest() and r["partition"] == "train"
    for r, x in zip(rows, a)
)
groups = [
    {r["patient_key"] for r in rows if r["cohort"] == c}
    for c in ["paired", "additional"]
]
assert len(groups[0]) == len(groups[1]) == 12 and groups[0].isdisjoint(groups[1])
print("PASS: matching images, training partitions, 24 groups")
for f in sorted(set(x["family"] for x in rows)):
    subset = [x for x in rows if x["family"] == f]
    changes = sum(x["label_v1"] != x["proxy_label"] for x in subset)
    print(f, changes, "label changes")
    if f in ("bias", "zipper", "clean"):
        for g in sorted(set(x["severity"] for x in subset)):
            level = [x for x in subset if x["severity"] == g]
            print(
                g,
                *(
                    round(np.mean([float(x[k]) for x in level]), 4)
                    for k in ["global_score", "utility"]
                ),
                dict(Counter(x["proxy_label"] for x in level)),
            )
            if f == "zipper" and g == "3":
                print(
                    "matched stripe column",
                    sum(
                        x["line_axis"] == "column"
                        and int(x["line_index"])
                        == json.loads(x["parameters"])["steps"][0]["column"]
                        for x in level
                    ),
                )
