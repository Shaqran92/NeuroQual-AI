"""Independent allocation and integrity checks. Run from FYP-II."""

import csv
import hashlib
import collections as C
import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "src"))
import build  # noqa: E402
from dataset import load_image  # noqa: E402


def read(name):
    with (base / name).open(newline="") as f:
        return list(csv.DictReader(f))


def require(test, msg):
    if not test:
        raise RuntimeError(msg)


def verify():
    images = read("manifests/slices.csv")
    volumes = read("manifests/volumes.csv")
    original = read("../Project/data/processed/slices_manifest.csv")
    extras = read("../Project/data/extra/extra_slices_manifest.csv")
    source = {r["image_filename"]: r for r in original + extras}
    require(len(images) == len(source) == len(original) + len(extras), "row count")
    require(
        set(source) == {Path(x["image_path"]).name for x in images}, "file coverage"
    )
    parts = {v["volume_id"]: v["partition"] for v in volumes}
    require(len(parts) == len(volumes), "duplicate volumes")
    seen = C.defaultdict(set)
    counts = C.Counter()
    labels = C.Counter()
    sites = C.defaultdict(set)
    used = set()
    eligible = set()
    allfiles = {r["image_path"]: r for r in images}
    for x in images:
        s = x["volume_id"]
        p = x["partition"]
        k = x["patient_key"]
        src = source[Path(x["image_path"]).name]
        require(
            src["subject_id"] == s and x["legacy_label"] == src["quality_label"],
            "mapping mismatch",
        )
        require(
            k == (s.split("_MR")[0] if s.startswith("OAS") else s.rsplit("-", 1)[0]),
            "patient derivation",
        )
        require(parts[s] == p, "volume assignment")
        require(
            x["source_slice_id"]
            == s + "/z" + src.get("slice_idx", src.get("slice_z", "")),
            "parent mismatch",
        )
        if p == "quarantine":
            continue
        if s.startswith("BraTS-GLI"):
            require(
                p in ("train", "validation", "calibration", "test"), "GLI partition"
            )
            sites[k].add(x["site"])
        elif s.startswith("OAS"):
            require(p == "external_oasis", "external leakage")
        else:
            require(p == "reserve", "extra cohort leakage")
        for col in [
            "patient_key",
            "volume_id",
            "source_slice_id",
            "pixel_hash",
            "sha256",
        ]:
            seen[col, x[col]].add(p)
        if p not in used:
            require(load_image(x).shape == (128, 128), "loader")
            used.add(p)
        if x["duplicate_of"]:
            keep = allfiles[x["duplicate_of"]]
            require(
                not keep["duplicate_of"]
                and keep["pixel_hash"] == x["pixel_hash"]
                and keep["source_slice_id"] == x["source_slice_id"],
                "duplicate reference",
            )
            continue
        key = (x["source_slice_id"], x["pixel_hash"])
        require(key not in eligible, "repeated pixels from same source")
        eligible.add(key)
        counts[p] += 1
        if x["severity"] != "1":
            labels[p, x["legacy_label"]] += 1
    for v in volumes:
        if v["volume_hash"] and v["partition"] != "quarantine":
            seen["raw", v["volume_hash"]].add(v["partition"])
    require(all(len(ps) == 1 for ps in seen.values()), "cross-partition overlap")
    require(
        used
        == {"train", "validation", "calibration", "test", "external_oasis", "reserve"},
        "missing partition",
    )
    require(
        all(labels[p, label] > 0 for p in used for label in ["0", "1"]), "single class"
    )
    repeated = build.allocate(
        {k: ",".join(sorted(s)) for k, s in reversed(list(sites.items()))}
    )
    require(
        all(seen["patient_key", k] == {p} for k, p in repeated.items()),
        "unstable split",
    )
    for x in read("reports/conflicts.csv"):
        require(
            all(not seen["patient_key", k] for k in x["groups"].split()),
            "unresolved candidate in active data",
        )
    # Check every repeated visit without embedding individual subject IDs.
    visits = C.defaultdict(set)
    for volume, partition in parts.items():
        if volume.startswith(("BraTS-GLI-", "OAS1_")):
            group = volume.split("_MR")[0] if volume.startswith("OAS") else volume.rsplit("-", 1)[0]
            visits[group].add(partition)
    require(all(len(v) == 1 for v in visits.values()), "repeat regression")
    build.save(
        "reports/binary_counts.csv",
        [
            dict(
                partition=p,
                good=labels[p, "0"],
                reject=labels[p, "1"],
                total_including_borderline=n,
            )
            for p, n in sorted(counts.items())
        ],
    )
    digest = hashlib.sha256((base / "manifests/slices.csv").read_bytes()).hexdigest()
    (base / "reports/verified.sha256").write_text(digest)
    print(
        "PASS: coverage, ID grouping, repeated sessions, raw/image hashes, deterministic allocation, loader, both classes and cohort isolation"
    )


if __name__ == "__main__":
    verify()
