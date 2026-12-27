"""Train only on development training cases, with group-disjoint threshold fitting."""

from p7_io import OUT, OLD, records, read, save, table, sha
import numpy as np
import hashlib
import json
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from p5_stats import draws_for, report


def arrays(split):
    p = OUT / (split + "_spatial.npy")
    if sha(p) != json.loads(p.with_suffix(".json").read_text())["digest"]:
        raise ValueError("Features changed")
    return np.load(p)


def align(path, rows):
    rr = read(path)
    index = {x["sha256"]: float(x["score"]) for x in rr}
    if len(index) != len(rr) or set(index) != {x["sha256"] for x in rows}:
        raise ValueError(path)
    return np.array([index[x["sha256"]] for x in rows])


def fusion(base, expert, cut):
    # Relative decision margin only. A zero margin corresponds to the chosen cutoff.
    return np.maximum(base, np.clip(0.5 + (expert - cut), 0, 1))


def summarize(scores, rows, prefix):
    y = np.array([int(r["target"]) for r in rows])
    g = np.array([r["patient_key"] for r in rows])
    draws = draws_for(g)
    summary = []
    boots = {}
    by = []
    for name, s in scores.items():
        pred = (s >= 0.5).astype(int)
        m, boots[name] = report(y, s, pred, g, draws)
        for fam, lev in [
            ("bias", "3"),
            ("zipper", "3"),
            ("motion", "2"),
            ("clean", "0"),
        ]:
            sel = np.array([(r["family"], r["severity"]) == (fam, lev) for r in rows])
            pos = sel & (y == 1)
            neg = sel & (y == 0)
            m[fam + "_tp"] = int(pred[pos].sum())
            m[fam + "_fp"] = int(pred[neg].sum())
        summary.append(dict(model=name, **m))
        for fam in sorted(set(r["family"] for r in rows)):
            sel = np.array([r["family"] == fam for r in rows])
            pos = sel & (y == 1)
            neg = sel & (y == 0)
            by.append(
                dict(
                    model=name,
                    family=fam,
                    positive=pos.sum(),
                    detected=pred[pos].sum(),
                    negative=neg.sum(),
                    false_rejects=pred[neg].sum(),
                )
            )
    table(OUT / (prefix + "_metrics.csv"), summary)
    table(OUT / (prefix + "_artifact.csv"), by)
    table(
        OUT / (prefix + "_predictions.csv"),
        [
            dict(sha256=r["sha256"], **{k: a[i] for k, a in scores.items()})
            for i, r in enumerate(rows)
        ],
    )
    return boots


def main():
    train = records("train")
    val = records("validation")
    x = arrays("train")
    v = arrays("validation")
    target = np.array([int(r["target"]) for r in train])
    positive = np.array([r["family"] == "bias" and r["target"] == "1" for r in train])
    hold = np.array(
        [
            int(hashlib.sha256(("p7/" + r["patient_key"]).encode()).hexdigest(), 16) % 5
            == 0
            for r in train
        ]
    )
    good = (target == 0) & hold
    fit = (~hold) & ((target == 0) | positive)
    scores = {}
    info = {}
    for name, cols in [
        ("full", list(range(9))),
        ("center", list(range(9, 18))),
        ("corners", list(range(18, 27))),
        ("full_spatial", list(range(9)) + list(range(27, 42))),
    ]:
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
        )
        clf.fit(x[:, cols], target)
        scores[name] = clf.predict_proba(v[:, cols])[:, 1]
        joblib.dump(clf, OUT / (name + ".joblib"), compress=1)
        print(name, flush=True)
        if name not in ["full", "full_spatial"]:
            continue
        aux = HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=False,
            max_iter=120,
            max_leaf_nodes=15,
            random_state=42,
            l2_regularization=1,
        )
        aux.fit(x[fit][:, cols], positive[fit].astype(int))
        rank = np.sort(aux.predict_proba(x[good][:, cols])[:, 1])[::-1]
        cut = float(np.nextafter(rank[int(0.005 * len(rank))], np.inf))
        prob = aux.predict_proba(v[:, cols])[:, 1]
        joblib.dump(
            dict(model=aux, cut=cut, columns=cols),
            OUT / ("expert_" + name + ".joblib"),
            compress=1,
        )
        info[name] = dict(
            training_positives=int(positive[fit].sum()),
            training_negatives=int((target[fit] == 0).sum()),
            hold_good=len(rank),
            hold_false=int((rank >= cut).sum()),
            cut=cut,
        )
        for seed in (42, 17, 73):
            model = "compact_" + str(seed)
            if model not in scores:
                scores[model] = align(OLD / f"utility_{seed}/validation.csv", val)
            scores[model + "_" + name] = fusion(scores[model], prob, cut)
    save(OUT / "expert.json", info)
    b = summarize(scores, val, "ablation")
    pairs = [("full_spatial", "full"), ("center", "full"), ("corners", "full")]
    for seed in (42, 17, 73):
        k = f"compact_{seed}"
        pairs.extend([(k + "_full_spatial", k), (k + "_full_spatial", k + "_full")])
    diffs = []
    for a, c in pairs:
        d = b[a] - b[c]
        lo, hi = np.quantile(d, [0.025, 0.975])
        diffs.append(dict(first=a, second=c, lower=lo, upper=hi))
    table(OUT / "paired_intervals.csv", diffs)


if __name__ == "__main__":
    main()
