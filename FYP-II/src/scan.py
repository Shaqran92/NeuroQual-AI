from pathlib import Path
import numpy as np
import hashlib
import csv
import io
from concurrent.futures import ThreadPoolExecutor

base = Path(__file__).resolve().parents[1]
root = base.parent


def inspect(p):
    raw = p.read_bytes()
    a = np.load(io.BytesIO(raw), allow_pickle=False)
    if a.shape != (128, 128) or not np.isfinite(a).all() or a.max() == a.min():
        raise ValueError(str(p))
    thumb = None
    if "_clean_" in p.name:
        thumb = a.astype("f").reshape(16, 8, 16, 8).mean((1, 3)).flatten()
        thumb -= thumb.mean()
        thumb /= max(float(np.linalg.norm(thumb)), 1e-10)
    return [
        p.relative_to(root).as_posix(),
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(a.astype("<f4").tobytes()).hexdigest(),
        str(a.dtype),
        a.min(),
        a.max(),
    ], thumb


if __name__ == "__main__":
    thumbs = {}
    with (
        (base / "cache/images.csv").open("w", newline="") as f,
        ThreadPoolExecutor(6) as pool,
    ):
        w = csv.writer(f)
        w.writerow(["path", "sha256", "pixels", "dtype", "min", "max"])
        for tree in ["Project", "Google Colab"]:
            for row, t in pool.map(
                inspect, sorted((root / tree / "data").rglob("*.npy"))
            ):
                w.writerow(row)
                if tree == "Project" and t is not None:
                    thumbs[row[0]] = t
            f.flush()
    np.savez(base / "cache/thumbs.npz", **thumbs)
