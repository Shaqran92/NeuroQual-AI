"""Phase 7 input identity and aligned development arrays."""

from pathlib import Path
import hashlib
import json
import csv

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "runs/phase7"
OLD = BASE / "runs/phase6_recovery"
P5 = BASE / "runs/phase5"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def atomic(p, fn):
    import time

    t = p.with_name(p.name + ".partial")
    fn(t)
    for i in range(20):
        try:
            t.replace(p)
            return
        except PermissionError:
            time.sleep(0.25)
    t.replace(p)


def save(p, obj):
    atomic(p, lambda t: t.write_text(json.dumps(obj, indent=2, allow_nan=False)))


def table(p, rr):
    def write(t):
        with t.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)

    atomic(p, write)


def records(split):
    if split not in ["train", "validation"]:
        raise ValueError("development only")
    path = P5 / (split + ".csv")
    if sha(path) != json.loads((P5 / "coverage.json").read_text())[split]["sha256"]:
        raise ValueError(path)
    with path.open() as f:
        return [
            {
                k: r[k]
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
            for r in csv.DictReader(f)
        ]


def check():
    frozen = json.loads((P5 / "checksums.json").read_text())
    for p, v in frozen.items():
        if sha(BASE / p) != v:
            raise ValueError(p)
    if (
        sha(BASE / "runs/phase4/index.csv")
        != json.loads((P5 / "coverage.json").read_text())["index"]
    ):
        raise ValueError("index")
    done = list(OLD.glob("*/complete.json"))
    if len(done) != 9:
        raise ValueError("Incomplete phase 6")
    for p in done:
        s = json.loads(p.read_text())
        for n, k in [("best.pt", "checkpoint"), ("validation.csv", "predictions")]:
            if sha(p.parent / n) != s[k]:
                raise ValueError(p)
    a, b = records("train"), records("validation")
    for k in ["patient_key", "source", "sha256"]:
        if {r[k] for r in a} & {r[k] for r in b}:
            raise ValueError("overlap")
    if (len(a), len(b)) != (53104, 12364):
        raise ValueError("coverage")
    print(
        "Verified all nine Phase 6 checkpoints and prediction files, Phase 5 lock, disjoint development cohorts",
        flush=True,
    )


if __name__ == "__main__":
    check()
