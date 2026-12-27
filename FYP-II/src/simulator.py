"""Seeded, single-slice magnitude MRI approximations. No fitted scanner parameters."""

from pathlib import Path
import hashlib
import json
import numpy as np
from scipy import ndimage as nd
from skimage.metrics import structural_similarity

BASE = Path(__file__).resolve().parents[1]
CONFIG = json.loads((BASE / "config/simulator.json").read_text())
FAMILIES = (
    "motion",
    "rician",
    "truncation",
    "low_resolution",
    "bias",
    "fov",
    "zipper",
    "mixed",
)


def seed_for(key, tag, config=CONFIG):
    return int.from_bytes(
        hashlib.sha256(
            json.dumps([config["version"], config["seed"], key, tag]).encode()
        ).digest()[:8],
        "little",
    )


def validate(x):
    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 2
        or min(x.shape) < 32
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
        or np.ptp(x) < 1e-6
    ):
        raise ValueError("Expected nonconstant finite normalized 2D slice")
    return x


def simulate(image, key, family="clean", level=0, config=CONFIG):
    """All variants of a source share the same base noise realization."""
    x = validate(image)
    if not (
        (family == "clean" and level == 0)
        or (family in FAMILIES and level in (1, 2, 3))
    ):
        raise ValueError("Invalid family or grade")
    h, w = x.shape
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    y, z = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    floor_seed = seed_for(key, "floor", config)
    rng = np.random.default_rng(floor_seed)
    floor = rng.uniform(*config["floor_sigma"])
    noise = floor * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
    meta = dict(floor_seed=floor_seed, floor_sigma=floor, steps=[])
    signal = x.astype(complex)
    steps = {"clean": (), "mixed": ("bias", "motion", "truncation", "rician")}.get(
        family, (family,)
    )
    for name in steps:
        seed = seed_for(key, name, config)
        rng = np.random.default_rng(seed)
        p = config[name][level - 1]
        info = dict(name=name, seed=seed, value=p)
        if name == "motion":
            shift, angle, count = p
            spectrum = np.fft.fft2(signal)
            info["poses"] = []
            blocks = np.array_split(np.fft.fftshift(np.arange(h)), 10)
            for i in rng.permutation(10)[:count]:
                dy, dx, deg = (
                    rng.choice([-1, 1], 3)
                    * rng.uniform(0.6, 1, 3)
                    * [shift, shift, angle]
                )
                moved = nd.rotate(signal, deg, reshape=False, order=1, mode="constant")
                lines = blocks[i]
                spectrum[lines] = np.fft.fft2(moved)[lines] * np.exp(
                    -2j * np.pi * (ky[lines] * dy + kx * dx)
                )
                info["poses"].append([int(i), dy, dx, deg])
            signal = np.fft.ifft2(spectrum)
        elif name == "rician":
            signal += p * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
        elif name == "truncation":
            signal = np.fft.ifft2(
                np.fft.fft2(signal) * ((abs(ky) <= p / 2) & (abs(kx) <= p / 2))
            )
        elif name == "low_resolution":
            # Gaussian apodization differs from the abrupt rectangular cutoff.
            signal = np.fft.ifft2(
                np.fft.fft2(signal)
                * np.exp(-np.log(2) * (kx * kx + ky * ky) / (p / 2) ** 2)
            )
        elif name == "bias":
            a = rng.uniform(0, 2 * np.pi)
            field = z * np.cos(a) + y * np.sin(a) + 0.35 * (z * z + y * y)
            signal *= 1 + p * field / np.max(abs(field))
            info["angle"] = a
        elif name == "fov":
            cols = np.flatnonzero((x > 0.05).any(axis=0))
            if not len(cols):
                raise ValueError("No anatomy for FOV cut")
            n = max(1, round(p * (cols[-1] - cols[0] + 1)))
            left = bool(rng.integers(2))
            signal[
                :, slice(None, cols[0] + n) if left else slice(cols[-1] - n + 1, None)
            ] = 0
            info["side"] = "left" if left else "right"
        elif name == "zipper":
            # Coherent tone at a fixed readout frequency over phase encodes.
            col = int(rng.integers(w // 4, 3 * w // 4))
            line = np.zeros_like(signal)
            line[:, col] = p * np.exp(1j * rng.uniform(0, 2 * np.pi, h))
            signal = np.fft.ifft2(np.fft.fft2(signal) + np.fft.fft2(line))
            info["column"] = col
        meta["steps"].append(info)
    return np.clip(abs(signal + noise), 0, 1).astype("float32"), meta


def grade(u, theta, half_band):
    if not (0 <= u <= 1 and 0 <= half_band < min(theta, 1 - theta)):
        raise ValueError("Invalid utility or cutoff")
    if u < theta - half_band:
        return "REJECT"
    if u > theta + half_band:
        return "GOOD"
    return "BORDERLINE"


def score(reference, observed, brain, lesion=None, config=CONFIG):
    a, b = validate(reference), validate(observed)
    mask = np.asarray(brain, bool)
    if (
        a.shape != b.shape
        or mask.shape != a.shape
        or mask.sum() < 64
        or a[mask].std() < 1e-6
    ):
        raise ValueError("Invalid clean mask or reference")
    _, ss = structural_similarity(a, b, data_range=1.0, win_size=7, full=True)

    def retention(v, w):
        return (min(v, w) + 1e-12) / (max(v, w) + 1e-12)

    def edge(x):
        return nd.laplace(nd.gaussian_filter(x, 1))[mask].var()

    def contrast(x):
        lo, hi = np.percentile(x[mask], [10, 90])
        return hi - lo

    metrics = [
        np.clip(ss[mask].mean(), 0, 1),
        retention(edge(a), edge(b)),
        retention(contrast(a), contrast(b)),
    ]
    weights = np.asarray(config["weights"])
    if weights.shape != (3,) or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must sum to one")
    u = float(np.clip(weights @ metrics, 0, 1))
    result = dict(
        ssim=metrics[0],
        edge=metrics[1],
        contrast=metrics[2],
        utility=u,
        proxy_label=grade(u, config["theta"], config["half_band"]),
        roi_ssim=None,
        cnr_reference=None,
        cnr_observed=None,
    )
    if lesion is not None:
        roi = np.asarray(lesion, bool)
        if roi.shape != mask.shape:
            raise ValueError("Mismatched lesion")
        roi = roi & mask
        ring = nd.binary_dilation(roi, iterations=5) & mask & ~roi
        if roi.sum() >= 10 and ring.sum() >= 10:
            result["roi_ssim"] = ss[roi].mean()
            for name, x in [("reference", a), ("observed", b)]:
                if x[ring].std() > 1e-6:
                    result["cnr_" + name] = (
                        abs(x[roi].mean() - x[ring].mean()) / x[ring].std()
                    )
    return result
