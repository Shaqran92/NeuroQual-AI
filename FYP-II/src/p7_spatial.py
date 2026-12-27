"""Image-only low-frequency and region controls for Phase 7."""

from p7_io import OUT, records, sha, save
import numpy as np
from phase4_dataset import image
import time

Y, X = np.mgrid[-1:1:128j, -1:1:128j]
R = X * X + Y * Y
TILES = np.mgrid[-0.9375:0.9375:16j, -0.9375:0.9375:16j].reshape(2, -1).T


def region(x, mask):
    # Local derivatives use only pixels whose immediate neighbours are in the region.
    inner = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    a = x[mask]
    c = x[1:-1, 1:-1][inner]
    if len(c) < 20:
        return [0.0] * 9
    u = x[2:, 1:-1][inner] - c
    v = x[1:-1, 2:][inner] - c
    lap = u + v + x[:-2, 1:-1][inner] + x[1:-1, :-2][inner] - 2 * c
    return [
        a.mean(),
        a.std(),
        *np.percentile(a, [10, 90]),
        abs(u).mean(),
        abs(v).mean(),
        lap.var(),
        abs(lap).mean(),
        abs(lap).clip(max=0.05).mean(),
    ]


def spatial(x):
    # Bright tissue intensities in fixed tiles. Fit a linear gain trend in log space.
    t = x.reshape(16, 8, 16, 8).transpose(0, 2, 1, 3).reshape(256, 64)
    good = (t > 0.14).sum(1) >= 32
    if good.sum() < 8:
        return [0.0] * 15
    t = np.partition(t[good], (33, 51, 58), axis=1)
    xy = TILES[good]
    data = []
    for k in (33, 51, 58):
        y = np.log(t[:, k].clip(0.05))
        A = np.column_stack([np.ones(len(y)), xy])
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        fitted = A @ coef
        data.extend(
            [
                np.linalg.norm(coef[1:]),
                fitted.std(),
                (y - fitted).std(),
                y.std(),
                np.ptp(np.percentile(y, [10, 90])),
            ]
        )
    return data


def extract():
    for split in ("train", "validation"):
        start = time.perf_counter()
        rr = records(split)
        p = OUT / (split + "_spatial.npy")
        data = np.empty((len(rr), 42), dtype="float32")
        for i, r in enumerate(rr):
            x = image(r)
            # Fixed central ellipse and fixed outside corners provide anatomy and background proxies.
            data[i] = (
                region(x, np.ones_like(x, bool))
                + region(x, (X / 0.43) ** 2 + (Y / 0.55) ** 2 < 1)
                + region(x, R > 1.18)
                + spatial(x)
            )
            if i % 5000 == 0:
                print(split, i, round(time.perf_counter() - start, 1), flush=True)
        if not np.isfinite(data).all():
            raise ValueError("features")
        np.save(p, data)
        save(
            p.with_suffix(".json"),
            dict(seconds=time.perf_counter() - start, digest=sha(p)),
        )


if __name__ == "__main__":
    extract()

