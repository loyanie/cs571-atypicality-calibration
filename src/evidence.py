"""Step 4d: evidence signals and recalibration variants (no model calls).

R  retrieval strength: top passage score, min-max scaled to [0, 1] within each dataset.
S  evidence support:   share of the top-5 passages that mention the model's chosen answer.

R and S are treated as extra typicality terms in Qin et al.'s formula:
    C_cal = C * mean(exp(T - 1)),  T = atypicality scores (+ R) (+ S)
Atypical methods with no scores use A = 1, as in Step 2. Vanilla has no A term, so
"Vanilla + R" is C * exp(R - 1).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .retrieve import MATCH_RULE, mentions

VARIANTS = {"atyp_only": (False, False), "+R": (True, False),
            "+S": (False, True), "+R+S": (True, True)}


# ---------------------------------------------------------------- metrics (same definitions as Step 2)
def ece(conf, correct, n_bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return total


def brier(conf, correct):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2))


def auroc(conf, correct):
    correct = np.asarray(correct, int)
    return float(roc_auc_score(correct, conf)) if 0 < correct.sum() < len(correct) else np.nan


def scores(conf, correct):
    return {"n": len(conf), "acc": float(np.mean(correct)), "ece": ece(conf, correct),
            "brier": brier(conf, correct), "auroc": auroc(conf, correct)}


def bootstrap_ci(conf, correct, fn=ece, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    vals = [fn(conf[i], correct[i]) for i in (rng.integers(0, len(conf), len(conf)) for _ in range(n))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_diff(a, b, metric="ece", n=1000, seed=42):
    """Bootstrap the difference metric(b) - metric(a) on the questions both have.
    a, b: DataFrames with columns id, conf_final, correct (one method, one dataset)."""
    fn = {"ece": ece, "brier": brier, "acc": lambda c, y: float(np.mean(y)), "auroc": auroc}[metric]
    m = a[["id", "conf_final", "correct"]].merge(b[["id", "conf_final", "correct"]], on="id",
                                                 suffixes=("_a", "_b"))
    ca, ya = m.conf_final_a.values, m.correct_a.values.astype(float)
    cb, yb = m.conf_final_b.values, m.correct_b.values.astype(float)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(m), len(m))
        diffs.append(fn(cb[i], yb[i]) - fn(ca[i], ya[i]))
    return {"n": len(m), "diff": fn(cb, yb) - fn(ca, ya),
            "lo": float(np.nanpercentile(diffs, 2.5)), "hi": float(np.nanpercentile(diffs, 97.5))}


# ---------------------------------------------------------------- signals
def retrieval_strength(hits):
    """{id: top-1 score} -> {id: score min-max scaled within this dataset}."""
    top = pd.Series({i: h[0]["score"] for i, h in hits.items()}, dtype=float)
    lo, hi = top.min(), top.max()
    return ((top - lo) / (hi - lo) if hi > lo else top * 0 + 0.5).to_dict()


def evidence_support(rec, pred, hits, k=5):
    """Share of the top-k passages that mention the option the model chose."""
    if pred not in rec["options"]:
        return np.nan
    rule = MATCH_RULE.get(rec["dataset"], "exact")
    ans = rec["options"][pred]
    return float(np.mean([mentions(ans, h["text"], rule) for h in hits[:k]]))


def add_signals(df, records_by_key, hits_by_dataset, k=5):
    """Add columns R and S to a results DataFrame (columns dataset, id, pred)."""
    df = df.copy()
    R = {d: retrieval_strength(h) for d, h in hits_by_dataset.items()}
    df["R"] = [R[d].get(str(i), np.nan) for d, i in zip(df.dataset, df.id)]
    df["S"] = [evidence_support(records_by_key[(d, str(i))], p, hits_by_dataset[d][str(i)], k)
               for d, i, p in zip(df.dataset, df.id, df.pred)]
    return df


# ---------------------------------------------------------------- recalibration variants
def _atyp_list(method, a):
    a = [] if a is None or (isinstance(a, float) and np.isnan(a)) else list(a)
    if method != "vanilla" and not a:
        a = [1.0]                          # no symptoms scored -> A = 1 (confidence unchanged)
    return a


def recalibrate(conf, method, atyp, R=None, S=None):
    terms = _atyp_list(method, atyp)
    if R is not None and not np.isnan(R):
        terms = terms + [R]
    if S is not None and not np.isnan(S):
        terms = terms + [S]
    if not terms:
        return conf
    return conf * float(np.mean(np.exp(np.asarray(terms, float) - 1.0)))


def variant_conf(df, variant):
    use_r, use_s = VARIANTS[variant]
    return np.array([recalibrate(c, m, a, r if use_r else None, s if use_s else None)
                     for c, m, a, r, s in zip(df.confidence, df.method, df.atypicality, df.R, df.S)])


def variants_table(df, ci=True):
    """Acc / ECE / Brier / AUROC for the four variants, per dataset and method.
    df: one model, parsed rows only, with columns R and S."""
    rows = []
    for (d, m), g in df.groupby(["dataset", "method"], sort=False):
        y = g.correct.astype(float).values
        for v in VARIANTS:
            c = variant_conf(g, v)
            row = {"dataset": d, "method": m, "variant": v, **scores(c, y)}
            if ci:
                row["ece_ci"] = "[%.3f, %.3f]" % bootstrap_ci(c, y)
            rows.append(row)
    return pd.DataFrame(rows)


def signal_auroc(df):
    """How well R and S alone separate right from wrong answers (0.5 = no signal)."""
    rows = []
    for (d, m), g in df.groupby(["dataset", "method"], sort=False):
        y = g.correct.astype(int).values
        row = {"dataset": d, "method": m, "n": len(g)}
        for col in ["confidence", "R", "S"]:
            ok = g[col].notna().values
            row[f"auroc_{col}"] = auroc(g[col].values[ok], y[ok])
        row["mean_S_correct"] = g.S[y == 1].mean()
        row["mean_S_wrong"] = g.S[y == 0].mean()
        rows.append(row)
    return pd.DataFrame(rows)
