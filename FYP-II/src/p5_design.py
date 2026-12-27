"""Frozen synthetic robustness design. No dataset access at import or challenge construction."""

import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter
from p5_stats import clustered, balanced, draws_for

SIMPLE = ("motion", "rician", "truncation")
DIVERSE = SIMPLE + ("low_resolution", "bias", "fov", "zipper", "mixed")
CHALLENGE = ("ghost", "band", "dropout")


def rng_for(source, family):
    digest = hashlib.sha256(
        ("challenge1|42|" + source + "|" + family).encode()
    ).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def training_families(source, arm):
    if arm == "simple":
        return SIMPLE
    if arm == "diverse":
        return tuple(rng_for(source, "selection").choice(DIVERSE, 3, replace=False))
    raise ValueError(arm)


def severity_target(row, arm):
    if row["family"] == "clean":
        return 0
    if row["family"] not in training_families(row["source"], arm):
        return None
    return int(int(row["severity"]) >= 2)


def challenge(reference, source, family, strong):
    """Future locked test only. Generate paired strengths; labels indicate stress level."""
    x = np.asarray(reference, dtype=np.float64)
    if x.shape != (128, 128) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("input")
    if strong not in (0, 1) or family not in CHALLENGE:
        raise ValueError("grade or family")
    rng = rng_for(source, family)
    axis = int(rng.integers(2))
    y, z = np.mgrid[-1:1:128j, -1:1:128j]
    if family == "ghost":
        k = [0.04, 0.38][strong]
        signal = (1 - k) * x + k * np.roll(x, 64, axis=axis)
    elif family == "band":
        phase = rng.uniform(0, 2 * np.pi)
        pattern = np.sin(np.pi * rng.uniform(5, 10) * (z if axis else y) + phase)
        signal = x * (1 + [0.05, 0.55][strong] * pattern)
    else:
        cy, cx = rng.uniform(-0.28, 0.28, 2)
        d = ((y - cy) ** 2 + (z - cx) ** 2) ** 0.5
        disk = gaussian_filter((d < 0.32).astype(float), 2)
        signal = x * (1 - [0.08, 0.93][strong] * disk)
    sigma = rng.uniform(0.005, 0.03)
    return np.clip(
        np.hypot(signal + rng.normal(0, sigma, x.shape), rng.normal(0, sigma, x.shape)),
        0,
        1,
    ).astype("float32")


def paired_primary(y, groups, simple, diverse):
    """Inputs are aligned binary decisions keyed by the three prespecified seeds."""
    draws = draws_for(groups)
    diffs = []
    resamples = []
    for seed in (17, 42, 73):
        a = clustered(y, simple[seed], groups)
        b = clustered(y, diverse[seed], groups)
        diffs.append(balanced(b.sum(0)) - balanced(a.sum(0)))
        resamples.append(balanced(draws @ b) - balanced(draws @ a))
    return np.mean(diffs), np.quantile(np.mean(resamples, 0), [0.025, 0.975]), diffs
