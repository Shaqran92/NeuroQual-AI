"""Build an aggregate development dashboard without loading any MRI or test set."""

from pathlib import Path
from collections import Counter
from statistics import mean, stdev
import json
import csv
import hashlib
import time
import sys

ROOT = Path(__file__).resolve().parents[1] / "runs/phase6"


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write(p, text):
    temp = p.with_suffix(".next")
    temp.write_text(text, encoding="utf8")
    temp.replace(p)


def load(p):
    return json.loads(p.read_text())


def verify(path, done):
    for name, key in [("best.pt", "checkpoint"), ("validation.csv", "predictions")]:
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != done[key]:
            raise ValueError(name)
    data = read(path / "validation.csv")
    if len(set(r["sha256"] for r in data)) != load(path / "run.json")["validation"]:
        raise ValueError("validation coverage")
    sums = Counter((int(r["target"]), int(r["decision"])) for r in data)
    if [sums[y, p] for y in (0, 1) for p in (0, 1)] != [
        done[k] for k in ["tn", "fp", "fn", "tp"]
    ]:
        raise ValueError("confusion matrix")
    return data


def report():
    plan = load(ROOT / "plan.json")
    status = load(ROOT / "status.json")
    table = []
    by = {}
    totals = 0
    details = []
    for arm, seed in plan["queue"]:
        name = f"{arm}_{seed}"
        path = ROOT / name
        hist = read(path / "history.csv") if (path / "history.csv").exists() else []
        state = "Queued"
        if status.get("run") == name:
            state = status["stage"]
        values = ["—"] * 4
        if hist:
            selected = int(hist[-1]["best_epoch"])
            row = hist[selected - 1]
            values = [str(selected)] + [
                f"{float(row[k]):.2%}" for k in ["pba", "recall", "specificity"]
            ]
        if (path / "complete.json").exists():
            done = load(path / "complete.json")
            data = verify(path, done)
            totals += 1
            state = "Verified"
            by.setdefault(arm, []).append(done["pba"])
            if arm == "utility":
                for fam, level in [("bias", "3"), ("zipper", "3"), ("motion", "2")]:
                    group = [
                        r
                        for r in data
                        if r["family"] == fam
                        and r["severity"] == level
                        and r["target"] == "1"
                    ]
                    details.append(
                        f"| {seed} | {fam} | {level} | {sum(int(r['decision']) for r in group)} / {len(group)} |"
                    )
        table.append("| " + " | ".join([name, state, str(len(hist)), *values]) + " |")
    lines = [
        "# Phase 6 | Compact CNN training",
        "",
        f"Worker update {status['local_time']} local time. {totals} of {len(table)} runs verified. Latest stage **{status['stage']}**.",
        "",
        "Validation only. Simple and diverse predict simulated stress level. Utility predicts the v2.2 quality proxy on different examples. Compare scores only within an endpoint. Active rows show the selected epoch so far.",
        "",
        "| Run | State | Epochs | Selected | Patient-weighted balanced accuracy | Positive recall | Specificity |",
        "|---|---|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    for arm, vals in by.items():
        if len(vals) == 3:
            lines.append(
                f"{arm} mean across three seeds {mean(vals):.2%}, sample SD {stdev(vals):.2%}."
            )
    if details:
        lines.extend(
            [
                "",
                "## Utility validation failures to track",
                "",
                "| Seed | Artifact | Severity | Rejects detected |",
                "|---|---|---:|---:|",
                *details,
            ]
        )
    lines.extend(
        [
            "",
            "The worker writes a checkpoint after every complete epoch. An old timestamp may indicate a suspended computer or interrupted worker. See the [run guide](../../docs/phase6.md).",
        ]
    )
    write(ROOT / "progress.md", "\n".join(lines) + "\n")
    return status["stage"]


if __name__ == "__main__":
    previous = None
    while True:
        marker = (ROOT / "status.json").stat().st_mtime_ns
        try:
            if marker != previous:
                if report() in ("error", "paused", "complete"):
                    break
                previous = marker
        except PermissionError:
            pass
        if "--watch" not in sys.argv:
            break
        time.sleep(15)
