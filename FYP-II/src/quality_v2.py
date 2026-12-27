"""Full-reference research proxies. No corruption type, level or synthesis parameters are inputs."""

import json
import numpy as np
from scipy.ndimage import median_filter
from simulator import BASE, grade, score, validate

RULE = json.loads((BASE / "config/quality_v2.json").read_text())


def gain_span(a, b, mask):
    # Regress residual on signal times a smooth spatial basis. Separate global gain.
    y, x = np.mgrid[-1 : 1 : complex(a.shape[0]), -1 : 1 : complex(a.shape[1])]
    # Only fit smooth gain on visible tissue. Cropped regions still count in global SSIM.
    mask = mask & (a >= 0.1) & (b > 0.25 * a)
    if mask.sum() < 64:
        return 0.0
    x, y = x[mask], y[mask]
    design = np.column_stack((np.ones_like(x), x, y, x * y, x * x, y * y))
    matrix = design * a[mask, None]
    target = (b - a)[mask]
    keep = np.ones(len(target), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(matrix[keep], target[keep], rcond=None)[0]
        residual = target - matrix @ coef
        median = np.median(residual)
        keep = np.abs(residual - median) <= max(
            0.01, 3 * 1.4826 * np.median(abs(residual - median))
        )
    fitted = design @ coef
    return float(np.ptp(np.percentile(fitted, [5, 95])))


def narrow_line(residual, mask, min_pixels):
    # Outlying median absolute errors along rows or columns relative to nearby lines.
    best = (0.0, "none", -1)
    for axis, name in [(0, "column"), (1, "row")]:
        valid = np.flatnonzero(mask.sum(axis=axis) >= min_pixels)
        if len(valid) < 7:
            continue
        values = np.moveaxis(residual, axis, 0)[:, valid]
        region = np.moveaxis(mask, axis, 0)[:, valid]
        line = np.nanmedian(np.where(region, values, np.nan), axis=0)
        excess = line - median_filter(line, size=7, mode="reflect")
        mad = np.median(abs(excess - np.median(excess)))
        idx = int(np.argmax(excess))
        strength = float(excess[idx] - 4 * 1.4826 * mad)
        if strength > best[0]:
            best = strength, name, int(valid[idx])
    return best


def score_v2(reference, observed, brain, lesion=None, rule=RULE):
    old = score(reference, observed, brain, lesion)
    a, b = validate(reference), validate(observed)
    mask = np.asarray(brain, bool)
    span = gain_span(a, b, mask)
    line, axis, index = narrow_line(
        abs(b - a), mask & (b > 0.20 * a), rule["min_line_pixels"]
    )
    if min(rule["gain_span_at_zero"], rule["stripe_excess_at_zero"]) <= 0:
        raise ValueError("Invalid scales")
    bounds = dict(
        global_score=old["utility"],
        gain_score=max(0.0, 1 - span / rule["gain_span_at_zero"]),
        line_score=max(0.0, 1 - line / rule["stripe_excess_at_zero"]),
    )
    u = min(bounds.values())
    return {
        **old,
        **bounds,
        "label_v1": old["proxy_label"],
        "gain_span": span,
        "stripe_excess": line,
        "line_axis": axis,
        "line_index": index,
        "limiting_metric": min(bounds, key=bounds.get),
        "utility": u,
        "proxy_label": grade(u, rule["theta"], rule["half_band"]),
    }
