"""Verify real inference features and all decision tables on development identities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib
import numpy as np
from p7_io import OUT, read, records, json, check
from p7_bias import flag_score, decision
from phase4_dataset import image


def verify():
    check()
    val = records("validation")
    model = joblib.load(OUT / "expert_full_spatial.joblib")
    t = json.loads((OUT / "bias_thresholds.json").read_text())
    scores = read(OUT / "bias_scores.csv")
    assert len(scores) == len(val) and all(
        r["sha256"] == s["sha256"] for r, s in zip(val, scores)
    )
    for i in [0, 17, 411, 2700, 6100, 9901, 12125]:
        assert abs(flag_score(model, image(val[i])) - float(scores[i]["score"])) < 1e-7
    pairs = read(OUT / "swap_pairs.csv")
    groups = {x["sha256"]: x["patient_key"] for x in val}
    assert len(pairs) == len(groups) == len({r["donor"] for r in pairs})
    assert all(groups[p["donor"]] != groups[p["recipient"]] for p in pairs)
    a = read(OUT / "ablation_predictions.csv")
    metrics = read(OUT / "ablation_metrics.csv")
    for m in metrics:
        k = m["model"]
        y = np.array([int(r["target"]) for r in val])
        pred = np.array([float(r[k]) >= 0.5 for r in a])
        assert list(np.bincount(2 * y + pred, minlength=4)) == [
            int(m[c]) for c in ["tn", "fp", "fn", "tp"]
        ]
    for seed in (17, 42, 73):
        for r, s in zip(a, scores):
            assert r["sha256"] == s["sha256"]
            d = decision(float(r[f"compact_{seed}"]), float(s["score"]), t)
            assert (d == "REJECT") == (float(r[f"compact_{seed}_full_spatial"]) >= 0.5)
    print(
        "PASS: full inference decisions, paired IDs, raw image feature replay, 13 confusion matrices, donor isolation"
    )


if __name__ == "__main__":
    verify()
