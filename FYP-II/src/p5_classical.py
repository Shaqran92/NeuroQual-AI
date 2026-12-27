"""No test or calibration inputs. Estimators see image descriptors alone."""

from pathlib import Path
import json
import csv
import hashlib
import platform
import time
import numpy as np
import sklearn
import joblib
import scipy
from sklearn.metrics import roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from p5_features import writable, NAMES, BORDER, OUT
from p5_stats import weights

CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "config/phase5.json").read_text()
)


def data(split):
    if split not in ["train", "validation"]:
        raise ValueError(split)
    p = OUT / (split + ".csv")
    if (
        hashlib.sha256(p.read_bytes()).hexdigest()
        != json.loads((OUT / "coverage.json").read_text())[split]["sha256"]
    ):
        raise ValueError("Data changed")
    with p.open() as f:
        rec = list(csv.DictReader(f))
    x = np.array([[float(r[k]) for k in NAMES + BORDER] for r in rec])
    y = np.array([int(r["target"]) for r in rec])
    g = np.array([r["patient_key"] for r in rec])
    ids = [r["sha256"] for r in rec]
    if not np.isfinite(x).all() or len(ids) != len(set(ids)):
        raise ValueError("Feature integrity")
    return x, y, g, ids


def lap_rule(x, y, g):
    best = None
    for sign in [1, -1]:
        fpr, tpr, t = roc_curve(
            y, sign * x, sample_weight=weights(g), drop_intermediate=False
        )
        j = int(np.argmax(tpr - fpr))
        if best is None or (tpr - fpr)[j] > best[0]:
            best = (float(tpr[j] - fpr[j]), sign, float(t[j]))
    return best[1:]


def run():
    writable()
    x, y, g, ids = data("train")
    v, _, vg, vids = data("validation")
    if set(g) & set(vg) or set(ids) & set(vids):
        raise ValueError("Leakage")
    sign, cut = lap_rule(x[:, NAMES.index("lap_var")], y, g)
    scores = {
        "majority": np.full(len(v), float(y.mean())),
        "laplacian": sign * v[:, NAMES.index("lap_var")],
    }
    settings = dict(
        sign=sign,
        threshold=cut,
        majority_prevalence=y.mean(),
        features=NAMES,
        border=BORDER,
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    for name, model in [
        (
            "logistic",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1500, class_weight="balanced", random_state=42
                ),
            ),
        ),
        ("forest", RandomForestClassifier(**CONFIG["forest"])),
        ("border_forest", RandomForestClassifier(**CONFIG["forest"])),
    ]:
        columns = (
            slice(len(NAMES), None) if name == "border_forest" else slice(0, len(NAMES))
        )
        t = time.perf_counter()
        model.fit(x[:, columns], y)
        settings[name + "_seconds"] = time.perf_counter() - t
        scores[name] = model.predict_proba(v[:, columns])[:, 1]
        joblib.dump(model, OUT / (name + ".joblib"), compress=1)
        np.testing.assert_allclose(
            joblib.load(OUT / (name + ".joblib")).predict_proba(v[:, columns])[:, 1],
            scores[name],
        )
        print(name, settings[name + "_seconds"], flush=True)
    with (OUT / "classical_scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", *scores])
        w.writerows(zip(vids, *scores.values()))
    (OUT / "classical.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    run()
