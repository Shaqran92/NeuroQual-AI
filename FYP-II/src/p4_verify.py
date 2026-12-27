"""Verify every packed array and write a compact searchable index only after coverage checks."""

import json

from p4_common import BASE, OUT, plan, dest, sha, np, csv, collections
from simulator import FAMILIES, grade, CONFIG
from quality_v2 import RULE


def require(ok, why):
    if not ok:
        raise ValueError(why)


def audit():
    settings = json.loads((OUT / "settings.json").read_text())
    require(
        settings["quality"] == RULE and settings["simulator"] == CONFIG,
        "config changed",
    )
    for name, h in settings["hashes"].items():
        require(
            sha(
                (
                    BASE / ("src" if name.endswith(".py") else "manifests") / name
                ).read_bytes()
            )
            == h,
            name,
        )
    volumes = plan()
    require(
        {p.stem for p in (OUT / "shards").glob("*.npz")}
        == {r["volume_id"] for r in volumes},
        "incomplete or extra shards",
    )
    families = [("clean", 0)] + [(f, g) for f in FAMILIES for g in (1, 2, 3)]
    with (OUT / "near_duplicates.csv").open() as f:
        flagged = {
            row[col] for row in csv.DictReader(f) for col in ("volume_a", "volume_b")
        }
    hold = {v["patient_key"] for v in volumes if v["volume_id"] in flagged}
    held = collections.Counter()
    counts = collections.Counter()
    by_family = collections.Counter()
    patients = {}
    raw = {}
    refs = {}
    hashes = set()
    bg = collections.defaultdict(list)
    paths = []
    replaced = 0
    fields = "review_hold partition patient_key volume_id source requested_z actual_z family severity index sha256 reference_sha foreground background_std utility proxy_label global_score label_v1 gain_score line_score limiting_metric ssim edge contrast roi_ssim cnr_reference cnr_observed".split()
    tmp = OUT / "index.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for v in volumes:
            name = v["volume_id"]
            p = v["partition"]
            require(
                patients.setdefault(v["patient_key"], p) == p
                and raw.setdefault(v["volume_hash"], p) == p,
                name,
            )
            path = dest(v, "shards")
            paths.append([name, sha(path.read_bytes()), sha(dest(v).read_bytes())])
            with np.load(path) as z:
                images = z["images"]
                rows = json.loads(z["records"].item())
            with np.load(dest(v)) as z:
                indices = z["indices"]
                reference = z["images"]
            n = len(v["requested"])
            require(
                len(set(indices)) == n
                and images.shape == (25 * n, 128, 128)
                and images.dtype == np.uint16
                and len(rows) == 25 * n,
                name,
            )
            for j, k in enumerate(indices):
                source = name + "/RAS_z" + str(k)
                refhash = sha(reference[j].tobytes())
                require(
                    refhash not in refs,
                    "duplicate reference " + source + " " + refs.get(refhash, ""),
                )
                refs[refhash] = source
                replaced += int(k != v["requested"][j])
                for offset, (family, g) in enumerate(families):
                    i = 25 * j + offset
                    r = rows[i]
                    require(
                        (
                            r["patient_key"],
                            r["volume_id"],
                            r["partition"],
                            r["source"],
                            r["index"],
                            r["family"],
                            r["severity"],
                            r["reference_sha"],
                        )
                        == (v["patient_key"], name, p, source, i, family, g, refhash),
                        source,
                    )
                    h = sha(images[i].tobytes())
                    require(
                        h == r["sha256"] and h not in hashes,
                        "duplicate or changed " + source,
                    )
                    hashes.add(h)
                    u = min(r["global_score"], r["gain_score"], r["line_score"])
                    label = grade(u, RULE["theta"], RULE["half_band"])
                    require(u == r["utility"] and r["proxy_label"] == label, source)
                    r["review_hold"] = int(v["patient_key"] in hold)
                    if r["review_hold"]:
                        held[p, label] += 1
                    writer.writerow(r)
                    counts[p, label] += 1
                    by_family[p, family, g, label] += 1
                    if not g and r["background_std"] is not None:
                        bg[p].append(r["background_std"])
    tmp.replace(OUT / "index.csv")
    with (OUT / "distribution.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partition", "family", "severity", "label", "count"])
        w.writerows([*k, n] for k, n in sorted(by_family.items()))
    summary = dict(
        volumes=len(volumes),
        groups=len(patients),
        sources=len(refs),
        relocated=replaced,
        images=len(hashes),
        partitions={
            p: dict(
                groups=list(patients.values()).count(p),
                volumes=list(raw.values()).count(p),
                review_hold=sum(held[p, k] for k in ("GOOD", "REJECT", "BORDERLINE")),
                binary_available=0
                if p == "reserve"
                else sum(counts[p, k] - held[p, k] for k in ("GOOD", "REJECT")),
                mean_control_background_std=float(np.mean(bg[p])),
                **{k: counts[p, k] for k in ("GOOD", "BORDERLINE", "REJECT")},
            )
            for p in sorted(set(patients.values()))
        },
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "verified.json").write_text(
        json.dumps(
            dict(index=sha((OUT / "index.csv").read_bytes()), volume_hashes=paths)
        )
    )
    print(summary)


if __name__ == "__main__":
    audit()
