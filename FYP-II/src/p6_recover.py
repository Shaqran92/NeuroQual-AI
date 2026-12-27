"""Isolated Phase 6 recovery. Preserve the original training code and input snapshot."""

import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs/phase6_recovery"


def atomic(path, write):
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.partial")
    write(tmp)
    for attempt in range(9 if path.name in ("status.json", "progress.md") else 50):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(min(0.04 * 2**attempt, 1.0))
    tmp.replace(path)


def status(**fields):
    import p6_progress as monitor

    data = dict(
        local_time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(), **fields
    )
    try:
        atomic(ROOT / "status.json", lambda p: p.write_text(json.dumps(data, indent=2)))
        if (ROOT / "plan.json").exists() and (fields.get("seen", 0) == 0):
            monitor.report()
    except Exception as exc:
        print("Nonfatal progress update:", repr(exc), data, file=sys.stderr, flush=True)


def main():
    import p6_train as trainer
    import p6_progress as monitor

    if not (ROOT / "original_hashes.json").is_file():
        raise RuntimeError("Missing recovery snapshot")
    trainer.ROOT = monitor.ROOT = ROOT
    trainer.atomic = atomic
    trainer.status = status
    monitor.write = lambda path, text: atomic(
        path,
        lambda p: p.write_text(
            text.replace("docs/phase6.md", "docs/phase6_recovery.md"), encoding="utf8"
        ),
    )
    trainer.main()


if __name__ == "__main__":
    main()
