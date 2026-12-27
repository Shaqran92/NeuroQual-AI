"""Common paired evaluation for phase 5 and frozen model comparisons."""

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score


def weights(groups):
    _, idx, count = np.unique(groups, return_inverse=True, return_counts=True)
    return 1 / count[idx]


def clustered(y, pred, groups):
    _, idx, count = np.unique(groups, return_inverse=True, return_counts=True)
    return (
        np.bincount(4 * idx + 2 * y + pred, minlength=4 * len(count)).reshape(-1, 4)
        / count[:, None]
    )


def balanced(m):
    tn, fp, fn, tp = m.T
    return (tn / (tn + fp) + tp / (tp + fn)) / 2


def report(y, score, pred, groups, draws):
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    matrix = clustered(y, pred, groups)
    bootstrap = balanced(draws @ matrix)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return dict(
        n=len(y),
        patients=len(matrix),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        patient_balanced_accuracy=balanced(matrix.sum(axis=0)),
        lower=low,
        upper=high,
        accuracy=(tp + tn) / len(y),
        balanced_accuracy=balanced(np.array([tn, fp, fn, tp])),
        reject_recall=tp / (tp + fn),
        specificity=tn / (tn + fp),
        precision=tp / max(tp + fp, 1),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        auroc=roc_auc_score(y, score),
        average_precision=average_precision_score(y, score),
    ), bootstrap


def draws_for(groups, seed=42, n=2000):
    k = len(np.unique(groups))
    return (
        np.random.default_rng(seed)
        .multinomial(k, np.full(k, 1 / k), size=n)
        .astype(float)
    )
