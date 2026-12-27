"""Inventory the historical notebook versions without executing them."""

from build import base, root, save
import hashlib
import json
import difflib
import platform
import numpy

rows = []
diff = []
for p in sorted((root / "Project/notebooks").glob("*.ipynb")):
    versions = []
    for f in [p, root / "Google Colab" / p.name]:
        raw = f.read_bytes()
        cells = [c for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
        versions.append(
            "".join("".join(c["source"]) + "\n" for c in cells).splitlines(True)
        )
        rows.append(
            dict(
                path=f.relative_to(root).as_posix(),
                sha256=hashlib.sha256(raw).hexdigest(),
                cells=len(cells),
                executed=sum(c.get("execution_count") is not None for c in cells),
                outputs=sum(len(c["outputs"]) for c in cells),
            )
        )
    diff.extend(
        difflib.unified_diff(
            *versions, fromfile=rows[-2]["path"], tofile=rows[-1]["path"]
        )
    )
save("reports/notebook_inventory.csv", rows)
(base / "reports/notebook_changes.diff").write_text("".join(diff), encoding="utf8")
(base / "reports/environment.json").write_text(
    json.dumps(
        dict(
            python=platform.python_version(),
            numpy=numpy.__version__,
            platform=platform.platform(),
        ),
        indent=2,
    )
)
files = []
for tree in [
    "Project",
    "Google Colab",
    "BraTS 2023 Dataset",
    "OASIS Cross Sectional Dataset",
    "FYP_context",
]:
    for p in sorted((root / tree).rglob("*")):
        if not p.is_file() or p.suffix == ".npy":
            continue
        stat = p.stat()
        files.append(
            dict(
                path=p.relative_to(root).as_posix(),
                size=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest()
                if stat.st_size < 25000000
                else "",
            )
        )
save("reports/source_snapshot.csv", files)
