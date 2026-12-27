"""Run from FYP-II. --cached requires completed scans and unchanged sources."""

import argparse
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--cached", action="store_true")
args = parser.parse_args()
for name in ["cache", "manifests", "reports", "runs"]:
    (base / name).mkdir(exist_ok=True)
steps = ["src/replay.py", "src/build.py", "tests/verify.py"]
if not args.cached:
    steps = [
        "src/inventory.py",
        "src/archives.py",
        "src/extra.py",
        "src/scan.py",
    ] + steps
for step in steps:
    print("Running", step, flush=True)
    subprocess.run([sys.executable, str(base / step)], check=True, cwd=base)
