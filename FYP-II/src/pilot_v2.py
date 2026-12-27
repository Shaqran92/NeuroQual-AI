"""Replay v1 exactly and check the same scoring rule on additional training groups."""

import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
import numpy as np
from pilot import extract, save, sheet
from simulator import BASE, CONFIG, FAMILIES, simulate, grade, seed_for
from quality_v2 import score_v2, RULE


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(name):
    if not name.isidentifier():
        raise ValueError("Choose a new simple run name")
    out = BASE / "runs" / name
    out.mkdir(exist_ok=False)
    old = BASE / "runs/phase3"
    previous = read(old / "labels.csv")
    if CONFIG != json.loads((old / "config.json").read_text()):
        raise ValueError("Original simulation changed")
    manifest = BASE / "manifests/slices.csv"
    if (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        != (BASE / "reports/verified.sha256").read_text().strip()
    ):
        raise ValueError("Split verification failed")
    allowed = {
        (r["patient_key"], r["volume_id"])
        for r in read(manifest)
        if r["partition"] == "train"
    }
    pool = [
        r
        for r in read(BASE / "manifests/volumes.csv")
        if r["partition"] == "train" and r["volume_id"].startswith("BraTS-GLI-")
    ]
    patients = {}
    for r in sorted(pool, key=lambda r: seed_for(r["volume_id"], "sample")):
        patients.setdefault(r["patient_key"], r)
    (archive,) = (BASE.parent / "BraTS 2023 Dataset").rglob(pool[0]["archive"])
    (out / "settings.json").write_text(
        json.dumps(dict(simulation=CONFIG, scoring=RULE), indent=2)
    )
    records = []
    images = []
    examples = []
    with zipfile.ZipFile(archive) as z:
        for i, r in enumerate(list(patients.values())[:24]):
            if (r["patient_key"], r["volume_id"]) not in allowed or r[
                "archive"
            ] != archive.name:
                raise ValueError("Unverified input")
            idx, ref, mask, roi = extract(z, r)
            key = r["volume_id"] + "/RAS_z" + str(idx)
            for f, g in [("clean", 0)] + [(f, g) for f in FAMILIES for g in (1, 2, 3)]:
                img, params = simulate(ref, key, f, g)
                digest = hashlib.sha256(img.tobytes()).hexdigest()
                result = score_v2(ref, img, mask, roi)
                j = len(images)
                if i < 12:
                    orig = previous[j]
                    if (
                        orig["sha256"] != digest
                        or orig["source"] != key
                        or abs(float(orig["utility"]) - result["global_score"]) > 1e-8
                    ):
                        raise ValueError("Legacy replay mismatch")
                if i == 0 and f in ("clean", "bias", "zipper"):
                    examples.append(
                        (
                            f
                            + " "
                            + str(g)
                            + "   %.2f to %.2f"
                            % (result["global_score"], result["utility"]),
                            img,
                        )
                    )
                records.append(
                    dict(
                        index=j,
                        cohort="paired" if i < 12 else "additional",
                        patient_key=r["patient_key"],
                        partition="train",
                        source=key,
                        family=f,
                        severity=g,
                        sha256=digest,
                        **result,
                        parameters=json.dumps(params),
                    )
                )
                images.append(img)
    if len(records) != 600 or len({r["sha256"] for r in records}) != 600:
        raise ValueError("Missing or repeated image")
    save(out / "labels.csv", records)
    np.save(out / "images.npy", np.stack(images))
    summary = []
    sensitivity = []
    for cohort in ("paired", "additional"):
        group = [r for r in records if r["cohort"] == cohort]
        for f, g in dict.fromkeys((x["family"], x["severity"]) for x in group):
            batch = [x for x in group if x["family"] == f and x["severity"] == g]
            counts = Counter(x["proxy_label"] for x in batch)
            summary.append(
                dict(
                    cohort=cohort,
                    family=f,
                    severity=g,
                    mean_v1=np.mean([x["global_score"] for x in batch]),
                    mean_v2=np.mean([x["utility"] for x in batch]),
                    changed=sum(x["proxy_label"] != x["label_v1"] for x in batch),
                    **{k: counts[k] for k in ["GOOD", "BORDERLINE", "REJECT"]},
                )
            )
        for t in (0.70, 0.75, 0.80):
            for metric in ("global_score", "utility"):
                counts = Counter(grade(r[metric], t, RULE["half_band"]) for r in group)
                sensitivity.append(
                    dict(
                        cohort=cohort,
                        metric=metric,
                        theta=t,
                        **{k: counts[k] for k in ["GOOD", "BORDERLINE", "REJECT"]},
                    )
                )
    save(out / "comparison.csv", summary)
    save(out / "sensitivity.csv", sensitivity)
    sheet(out / "examples.png", examples, 4)
    print("Verified 300 paired and 300 additional images")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "phase3_v2_2")
