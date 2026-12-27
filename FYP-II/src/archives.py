from pathlib import Path
import csv
import zipfile
import tarfile
import hashlib
import re
import gzip
from concurrent.futures import ThreadPoolExecutor

base = Path(__file__).resolve().parents[1]
root = base.parent


def disc(p):
    rows = []
    with tarfile.open(p, "r|gz", bufsize=1024 * 1024) as z:
        for m in z:
            if re.search(r"_mpr_n[0-9]+_anon_111_t88_gfc\.(hdr|img)$", m.name):
                rows.append(
                    [
                        p.name,
                        m.name.lstrip("./"),
                        m.size,
                        hashlib.sha256(z.extractfile(m).read()).hexdigest(),
                    ]
                )
    return rows


if __name__ == "__main__":
    with (base / "cache/archive.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["archive", "member", "bytes", "sha256"])
        for p in sorted((root / "BraTS 2023 Dataset").rglob("*.zip")):
            with zipfile.ZipFile(p) as z:
                for m in z.infolist():
                    if not m.is_dir():
                        digest = ""
                        if (
                            "-GLI-" in p.name
                            and "Training" in p.name
                            and m.filename.endswith("-t1n.nii.gz")
                        ):
                            digest = hashlib.sha256(
                                gzip.decompress(z.read(m))[352:]
                            ).hexdigest()
                        w.writerow([p.name, m.filename, m.file_size, digest])
            f.flush()
        with ThreadPoolExecutor(3) as pool:
            for rows in pool.map(
                disc, sorted((root / "OASIS Cross Sectional Dataset").rglob("*.tar.gz"))
            ):
                w.writerows(rows)
                f.flush()
