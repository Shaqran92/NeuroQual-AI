from pathlib import Path
import csv
import collections as C
import json
import re
import hashlib
import numpy as np

base = Path(__file__).resolve().parents[1]
root = base.parent
data = root / "Project/data"
cfg = json.loads((base / "config/protocol.json").read_text())


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows, fields=None):
    with (base / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group(s):
    m = re.fullmatch(r"(BraTS-(?:GLI|MEN|PED)-\d{5})-\d{3}|(OAS1_\d{4})_MR\d+", s)
    if not m:
        raise ValueError(s)
    return m[1] or m[2]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def allocate(sites):
    # Interleave each site's shuffled groups across the cumulative allocation.
    strata = C.defaultdict(list)
    for k, v in sites.items():
        strata[v].append(k)

    def rank(k):
        return hashlib.sha256(f"{cfg['seed']}/{k}".encode()).hexdigest()

    ordered = sorted(
        ((i + 0.5) / len(keys), rank(k), k)
        for keys in strata.values()
        for i, k in enumerate(sorted(keys, key=rank))
    )
    out = {}
    cum = 0
    start = 0
    for part, fraction in cfg["allocation"].items():
        cum += fraction
        end = round(cum * len(ordered))
        for _, _, k in ordered[start:end]:
            out[k] = part
        start = end
    check(len(out) == len(sites) and abs(cum - 1) < 1e-8, "allocation")
    return out


def audit():
    main = read(data / "processed/slices_manifest.csv")
    extra = read(data / "extra/extra_slices_manifest.csv")
    pilot = read(data / "pilot/slices_manifest.csv")
    images = read(base / "cache/images.csv")
    files = {r["path"]: r for r in images}
    archives = read(base / "cache/archive.csv")
    members = {(r["archive"], r["member"]): r for r in archives}
    for rec in read(base / "cache/extra_hashes.csv"):
        for a, m in members:
            if m == rec["member"]:
                members[a, m]["sha256"] = rec["sha256"]
    raw = read(data / "manifests/brats_manifest.csv")
    oasis = read(data / "manifests/oasis_manifest.csv")
    mapping = read(data / "extra/metadata/brats_hospital_sites_mapping.csv")
    site = {
        r["BraTS2023"]: r["Site No (represents the originating institution)"]
        for r in mapping
    }
    identities = C.defaultdict(set)
    for r in mapping:
        if r["BraTS2023"] and r["Local ID "].strip():
            identities[
                r["Cohort Name (if publicly available)"], r["Local ID "].strip()
            ].add(group(r["BraTS2023"]))
    check(all(len(v) == 1 for v in identities.values()), "review shared local IDs")
    paths = {
        r["subject_id"]: (r["zip_path"], r["internal_path"])
        for r in raw
        if r["sequence"] == "t1n" and "TrainingData" in r["zip_path"]
    }
    actual = C.defaultdict(list)
    for a, m in members:
        if m.endswith(".hdr") and a.endswith(".tar.gz"):
            actual[re.search(r"OAS1_\d+_MR\d+", m)[0]].append((a, m))
    corrections = []
    for r in oasis:
        s = r["subject_id"]
        candidates = actual[s]
        check(len(candidates) == 1, f"{s} has {len(candidates)} archive matches")
        a, m = paths[s] = candidates[0]
        check(s in m.split("/") and m.split("/")[-1].startswith(s + "_mpr_"), m)
        if (a, m) != (r["archive_filename"], r["internal_path"]):
            corrections.append(
                dict(
                    session=s,
                    old_archive=r["archive_filename"],
                    old_path=r["internal_path"],
                    archive=a,
                    actual_path=m,
                )
            )
    save(
        "reports/oasis_path_corrections.csv",
        corrections,
        ["session", "old_archive", "old_path", "archive", "actual_path"],
    )
    ids = {r["subject_id"] for r in main}
    check(
        ids == {s for s in paths if s.startswith(("BraTS-GLI", "OAS1"))},
        "main source IDs",
    )
    check({s for s in ids if s.startswith("BraTS")} <= site.keys(), "site map")
    check(
        {
            r["ID"]
            for r in read(data / "extra/metadata/oasis_test_retest_reliability.csv")
        }
        == {s for s in ids if s.endswith("MR2")},
        "repeat IDs",
    )
    old = C.defaultdict(set)
    sites = C.defaultdict(set)
    bykey = C.defaultdict(set)
    variants = C.defaultdict(set)
    used = set()
    rows = []
    lookup = {}
    copydiff = []
    for x in main + extra:
        s = x["subject_id"]
        k = group(s)
        z = x.get("slice_idx", x.get("slice_z"))
        src = f"{s}/z{z}"
        cohort = x.get("dataset", x.get("cohort"))
        folder = {
            "BraTS-2023-PED": "extra/pediatric",
            "BraTS-2023-MEN": "extra/meningioma",
        }.get(cohort, "processed")
        rel = "Project/data/" + folder + "/images/" + x["image_filename"]
        check(rel in files and rel not in used, rel)
        used.add(rel)
        f = files[rel]
        lookup[rel] = k
        other = files.get(rel.replace("Project/", "Google Colab/", 1))
        if not other or other["sha256"] != f["sha256"]:
            copydiff.append(rel)
        if "partition" in x:
            old[k].add(x["partition"])
        if s.startswith("BraTS-GLI"):
            sites[k].add(site[s])
        bykey["pixel", f["pixels"]].add(k)
        variants[src].add((x["corruption_family"], x["severity"]))
        rows.append(
            dict(
                dataset=cohort,
                patient_key=k,
                volume_id=s,
                source_slice_id=src,
                site=site.get(s, ""),
                partition="",
                image_path=rel,
                sha256=f["sha256"],
                pixel_hash=f["pixels"],
                family=x["corruption_family"],
                severity=x["severity"],
                legacy_label=x["quality_label"],
            )
        )
    check(len(used) == len(main) + len(extra), "rows")
    check(len(files) == 2 * len(used) + len(pilot), "image inventory")
    check(
        all("Project/data/pilot/images/" + x["image_filename"] in files for x in pilot),
        "pilot files",
    )
    check(
        all(
            len(v) == (4 if s.startswith(("BraTS-PED", "BraTS-MEN")) else 10)
            for s, v in variants.items()
        ),
        "variant completeness",
    )
    matches = C.defaultdict(list)
    for r in rows:
        matches[r["source_slice_id"], r["pixel_hash"]].append(r)
    duplicates = []
    for group_rows in matches.values():
        ordered = sorted(
            group_rows, key=lambda x: (int(x["severity"]), x["image_path"])
        )
        for i, r in enumerate(ordered):
            r["duplicate_of"] = ordered[0]["image_path"] if i else ""
            if i:
                duplicates.append(
                    dict(
                        excluded=r["image_path"],
                        kept=r["duplicate_of"],
                        label_conflict=int(
                            r["legacy_label"] != ordered[0]["legacy_label"]
                        ),
                    )
                )
    save("reports/duplicates.csv", duplicates, ["excluded", "kept", "label_conflict"])
    volume_rows = []
    missing = []
    for s in sorted({r["volume_id"] for r in rows}):
        k = group(s)
        a, m = paths[s]
        item = members.get((a, m))
        if m.endswith(".hdr"):
            item = members.get((a, m[:-3] + "img")) if item else None
        digest = item["sha256"] if item else ""
        if not item or not digest:
            missing.append(s)
        if digest:
            bykey["volume", digest].add(k)
        volume_rows.append(
            dict(
                patient_key=k,
                volume_id=s,
                archive=a,
                member=m,
                volume_hash=digest,
                partition="",
            )
        )
    check(all(int(x["bytes"]) > 0 for x in archives if x["sha256"]), "empty raw volume")
    check(not missing, "unresolved source files")
    conflicts = [
        dict(kind=t, identity=h, groups=" ".join(sorted(v)))
        for (t, h), v in bykey.items()
        if len(v) > 1
    ]
    with np.load(base / "cache/thumbs.npz") as obj:
        names = [n for n in obj.files if n in lookup]
        mat = np.stack([obj[n] for n in names])
    check(len(names) == len(variants), "clean coverage")
    near = []
    for start in range(0, len(names), 256):
        scores = mat[start : start + 256] @ mat.T
        for i, j in zip(*np.where(scores >= cfg["thumbnail_correlation"])):
            if start + i >= j:
                continue
            a, b = names[start + i], names[j]
            if lookup[a] == lookup[b]:
                continue
            corr = float(
                np.corrcoef(np.load(root / a).flatten(), np.load(root / b).flatten())[
                    0, 1
                ]
            )
            if corr >= cfg["full_correlation"]:
                near.append(dict(first=a, second=b, correlation=corr))
                conflicts.append(
                    dict(
                        kind="near",
                        identity=a + " " + b,
                        groups=lookup[a] + " " + lookup[b],
                    )
                )
    save("reports/conflicts.csv", conflicts, ["kind", "identity", "groups"])
    save("reports/near.csv", near, ["first", "second", "correlation"])
    quarantine = {k for r in conflicts for k in r["groups"].split()}
    parts = allocate(
        {k: ",".join(sorted(v)) for k, v in sites.items() if k not in quarantine}
    )
    for r in rows + volume_rows:
        k = r["patient_key"]
        r["partition"] = (
            "quarantine"
            if k in quarantine
            else parts.get(k, "external_oasis" if k.startswith("OAS") else "reserve")
        )
    save("manifests/volumes.csv", volume_rows)
    save("manifests/slices.csv", rows)
    transitions = [
        dict(
            patient_key=k,
            prior=" ".join(sorted(v)),
            partition="quarantine"
            if k in quarantine
            else parts.get(k, "external_oasis"),
        )
        for k, v in sorted(old.items())
    ]
    save("reports/transitions.csv", transitions)
    summary = {}
    for part in sorted({r["partition"] for r in rows}):
        subset = [x for x in rows if x["partition"] == part]
        summary[part] = {
            k: len({x[k] for x in subset})
            for k in ["patient_key", "volume_id", "source_slice_id", "image_path"]
        }
    summary.update(
        local_ids_checked=len(identities),
        oasis_path_corrections=len(corrections),
        duplicate_variants=len(duplicates),
        label_conflicts=sum(x["label_conflict"] for x in duplicates),
        old_conflicts=sum(len(v) > 1 for v in old.values()),
        quarantined_groups=len(quarantine),
        copy_differences=len(copydiff),
        image_files=len(files),
        pilot_excluded=len(pilot),
        raw_manifest_missing=sum(
            (r["zip_path"], r["internal_path"]) not in members for r in raw
        ),
        oasis_disc_field_errors=sum(
            str(r["disc_number"]).split(".")[0]
            != r["archive_filename"].split("disc")[-1].split(".")[0]
            for r in oasis
        ),
    )
    (base / "reports/summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    audit()
