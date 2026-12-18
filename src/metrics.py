"""Calibration metrics, as defined in Qin et al. (2024), Section 4.1."""
import numpy as np
from sklearn.metrics import roc_auc_score


def accuracy(correct):
    return float(np.mean(correct))


def ece(conf, correct, n_bins=10):
    """Expected Calibration Error with equal-width bins (paper Eq. 4)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def brier(conf, correct):
    """Mean squared error between confidence and correctness (paper Eq. 5)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2))


def auroc(conf, correct):
    """Can confidence tell right answers from wrong ones? 0.5 = no better than chance."""
    correct = np.asarray(correct)
    if correct.min() == correct.max():     # all right or all wrong: undefined
        return float("nan")
    return float(roc_auc_score(correct, conf))


METRICS = {"acc": lambda c, y: accuracy(y), "ece": ece, "brier": brier, "auroc": auroc}


def all_metrics(conf, correct):
    return {name: fn(conf, correct) for name, fn in METRICS.items()}


def bootstrap_ci(conf, correct, metric, n_boot=1000, seed=42):
    """95% interval for one metric by resampling questions with replacement."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    rng = np.random.default_rng(seed)
    fn = METRICS[metric]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(conf), len(conf))
        vals.append(fn(conf[idx], correct[idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _selftest():
    assert abs(ece([0.7] * 10, [1] * 7 + [0] * 3)) < 1e-9          # perfectly calibrated
    assert abs(ece([1.0] * 4, [0] * 4) - 1.0) < 1e-9               # fully overconfident
    assert abs(brier([1, 0], [1, 0])) < 1e-9
    assert auroc([0.9, 0.1], [1, 0]) == 1.0


_selftest()
