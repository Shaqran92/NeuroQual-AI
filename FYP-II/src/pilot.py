"""Small development run. Never writes to original data or review responses."""

import csv
import hashlib
import json
import gzip
import zipfile
import collections
import sys
import numpy as np
import nibabel as nib
from skimage.transform import resize
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulator import BASE, CONFIG, FAMILIES, simulate, score, grade, seed_for


def save(p, records):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def extract(z, r):
    raw = gzip.decompress(z.read(r["member"]))
    if hashlib.sha256(raw[352:]).hexdigest() != r["volume_hash"]:
        raise ValueError("Changed raw volume")
    scan = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(raw))
    seg = nib.as_closest_canonical(
        nib.Nifti1Image.from_bytes(
            gzip.decompress(z.read(r["member"].replace("-t1n.nii.gz", "-seg.nii.gz")))
        )
    )
    if scan.shape != seg.shape or not np.allclose(scan.affine, seg.affine):
        raise ValueError("Mask alignment")
    x = scan.get_fdata(dtype=np.float32)
    mask = x > 0
    valid = np.flatnonzero(mask.mean(axis=(0, 1)) >= 0.15)
    if not len(valid):
        raise ValueError("Insufficient foreground")
    idx = int(valid[len(valid) // 2])
    lo, hi = np.percentile(x[mask], [0.5, 99.5])
    if hi <= lo:
        raise ValueError("Constant source")

    def plane(a, label=False):
        return resize(
            np.rot90(a[:, :, idx]),
            (128, 128),
            order=0 if label else 1,
            anti_aliasing=not label,
            preserve_range=True,
        )

    return (
        idx,
        np.clip((plane(x) - lo) / (hi - lo), 0, 1).astype("float32"),
        plane(mask, True),
        plane(seg.get_fdata() > 0, True),
    )


def sheet(out, items, ncols, blind=False):
    nrows = (len(items) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 2, nrows * 2.25),
        squeeze=False,
        facecolor="#101824",
    )
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (title, img) in zip(axes.flat, items):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, color="white", fontsize=10 if blind else 8)
    fig.tight_layout(pad=0.65)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    (out / "config.json").write_text(json.dumps(CONFIG, indent=2))
    with (BASE / "manifests/volumes.csv").open() as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["partition"] == "train" and r["volume_id"].startswith("BraTS-GLI-")
        ]
    with (BASE / "manifests/slices.csv").open() as f:
        allowed = {
            (x["patient_key"], x["volume_id"])
            for x in csv.DictReader(f)
            if x["partition"] == "train"
        }
    if (
        hashlib.sha256((BASE / "manifests/slices.csv").read_bytes()).hexdigest()
        != (BASE / "reports/verified.sha256").read_text().strip()
    ):
        raise ValueError("Unverified splits")
    patients = {}
    for r in sorted(pool, key=lambda x: seed_for(x["volume_id"], "sample")):
        patients.setdefault(r["patient_key"], r)
    records = []
    images = []
    examples = []
    seen = set()
    (archive,) = (BASE.parent / "BraTS 2023 Dataset").rglob(pool[0]["archive"])
    with zipfile.ZipFile(archive) as z:
        for i, r in enumerate(list(patients.values())[:12]):
            if (r["patient_key"], r["volume_id"]) not in allowed or r[
                "archive"
            ] != archive.name:
                raise ValueError("Wrong source")
            idx, ref, brain, roi = extract(z, r)
            key = r["volume_id"] + "/RAS_z" + str(idx)
            if not i:
                examples.append(("Reference", ref))
            for family, level in [("clean", 0)] + [
                (f, grade_id) for f in FAMILIES for grade_id in (1, 2, 3)
            ]:
                img, params = simulate(ref, key, family, level)
                digest = hashlib.sha256(img.tobytes()).hexdigest()
                if digest in seen or np.array_equal(img, ref):
                    raise ValueError("Duplicate or unchanged " + family)
                seen.add(digest)
                metrics = score(ref, img, brain, roi)
                if not i and level in (0, 3):
                    examples.append((family + " %.3f" % metrics["utility"], img))
                records.append(
                    dict(
                        index=len(images),
                        source=key,
                        patient_key=r["patient_key"],
                        partition="train",
                        family=family,
                        severity=level,
                        sha256=digest,
                        background_std=img[~brain].std(),
                        **metrics,
                        parameters=json.dumps(params),
                    )
                )
                images.append(img)
    save(out / "labels.csv", records)
    np.save(out / "images.npy", np.stack(images))
    sheet(out / "examples.png", examples, 5)
    summary = []
    for f, grade_id in dict.fromkeys((r["family"], r["severity"]) for r in records):
        subset = [r for r in records if (r["family"], r["severity"]) == (f, grade_id)]
        u = [r["utility"] for r in subset]
        summary.append(
            dict(
                family=f,
                severity=grade_id,
                n=len(u),
                mean=np.mean(u),
                median=np.median(u),
                **{
                    k: sum(x["proxy_label"] == k for x in subset)
                    for k in ["GOOD", "BORDERLINE", "REJECT"]
                },
            )
        )
    save(out / "by_family.csv", summary)
    sensitivity = []
    for offset in (-0.05, 0, 0.05):
        t = CONFIG["theta"] + offset
        counts = collections.Counter(
            grade(r["utility"], t, CONFIG["half_band"]) for r in records
        )
        sensitivity.append(
            dict(theta=t, **{k: counts[k] for k in ("GOOD", "BORDERLINE", "REJECT")})
        )
    save(out / "sensitivity.csv", sensitivity)
    folder = out / "blinded"
    folder.mkdir()
    choices = np.random.default_rng(CONFIG["seed"]).permutation(len(images))[:100]
    review = [dict(code="R%03d" % (j + 1), index=int(k)) for j, k in enumerate(choices)]
    save(out / "private_key.csv", review)
    save(
        folder / "ratings_template.csv",
        [dict(code=x["code"], rating="", notes="") for x in review],
    )
    for start in range(0, 100, 20):
        sheet(
            folder / ("page_%02d.png" % (start // 20 + 1)),
            [(x["code"], images[x["index"]]) for x in review[start : start + 20]],
            5,
            True,
        )
    print(len(records), "unique examples", sensitivity)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "phase3"
    if not name.isidentifier():
        raise ValueError("Use a simple new run name")
    run(BASE / "runs" / name)
