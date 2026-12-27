"""Replay pandas sample(random_state=42) using its NumPy positional sampling method."""

from build import read, group, data, base
import numpy as np
import json

rows = read(data / "processed/slices_manifest.csv")


def pool(part):
    return [r for r in rows if r["partition"] == part and r["severity"] != "1"]


def sample(part, n):
    candidates = pool(part)
    return [
        candidates[i]
        for i in np.random.RandomState(42).choice(len(candidates), n, replace=False)
    ]


def keys(rows):
    return {group(x["subject_id"]) for x in rows}


def overlap(left, right):
    lk = keys(left)
    return dict(
        groups=len(lk & keys(right)),
        right_rows=sum(group(x["subject_id"]) in lk for x in right),
        same_files=len(
            {x["image_filename"] for x in left} & {x["image_filename"] for x in right}
        ),
    )


if __name__ == "__main__":
    test = pool("test")[:600]
    results = dict(
        train_pool_vs_test=overlap(pool("train"), test),
        sampled_train_vs_test=overlap(sample("train", 1000), test),
        sampled_validation_vs_calibration=overlap(
            sample("val", 300), sample("val", 400)
        ),
        sampled_train_vs_validation=overlap(sample("train", 1000), sample("val", 300)),
    )
    (base / "reports/pilot_replay.json").write_text(json.dumps(results, indent=2))
    print(results)
