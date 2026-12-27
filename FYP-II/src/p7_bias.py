"""Image-only bias flagger and exploratory review policy, independent of later calibration."""

import numpy as np
import joblib
import hashlib
from p7_io import OUT, OLD, records, table, save
from p7_spatial import region, spatial
from p7_ablation import arrays, align


def flag_score(model, image):
    a = np.asarray(image, dtype="float32")
    if a.shape != (128, 128) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected normalized 128x128 image")
    f = np.asarray(region(a, np.ones_like(a, bool)) + spatial(a), dtype="float32")
    return float(model["model"].predict_proba(f[None])[0, 1])


def decision(compact_score, bias_score, thresholds):
    if compact_score >= 0.5 or bias_score >= thresholds["reject"]:
        return "REJECT"
    if bias_score >= thresholds["review"]:
        return "REVIEW"
    return "ACCEPT"


def run():
    tr = records("train")
    v = records("validation")
    obj = joblib.load(OUT / "expert_full_spatial.joblib")
    hold = np.array(
        [
            r["target"] == "0"
            and int(hashlib.sha256(("p7/" + r["patient_key"]).encode()).hexdigest(), 16)
            % 5
            == 0
            for r in tr
        ]
    )

    def prob(data):
        return obj["model"].predict_proba(data[:, obj["columns"]])[:, 1]

    ref = np.sort(prob(arrays("train")[hold]))[::-1]
    score = prob(arrays("validation"))
    cut = {
        rate: float(np.nextafter(ref[int(rate * len(ref))], np.inf))
        for rate in (0.005, 0.01, 0.02, 0.05)
    }
    assert cut[0.005] == obj["cut"]
    save(
        OUT / "bias_thresholds.json",
        dict(reject=cut[0.005], review=cut[0.05], exploratory=cut),
    )
    y = np.array([int(r["target"]) for r in v])
    bias = np.array(
        [
            r["family"] == "bias" and r["severity"] == "3" and r["target"] == "1"
            for r in v
        ]
    )
    assert bias.sum() == 89
    result = []
    for seed in (42, 17, 73):
        base = align(OLD / f"utility_{seed}/validation.csv", v) >= 0.5
        reject = base | (score >= cut[0.005])
        for rate, t in cut.items():
            review = (score >= t) & ~reject
            result.append(
                dict(
                    seed=seed,
                    training_good_budget=rate,
                    threshold=t,
                    bias_rejects=(reject & bias).sum(),
                    bias_reviews=(review & bias).sum(),
                    bias_missed=(bias & ~(review | reject)).sum(),
                    reviews=review.sum(),
                    good_reviews=(review & (y == 0)).sum(),
                    extra_false_rejects=(reject & ~base & (y == 0)).sum(),
                    missed_rejects_overall=((y == 1) & ~(review | reject)).sum(),
                )
            )
    table(OUT / "review_tradeoff.csv", result)
    table(
        OUT / "bias_scores.csv",
        [dict(sha256=r["sha256"], score=s) for r, s in zip(v, score)],
    )


if __name__ == "__main__":
    run()
