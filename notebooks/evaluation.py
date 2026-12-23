"""Evaluation utilities for the account-opening fraud model.

All model comparisons in the project go through these functions so every
number is computed the same way.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def recall_at_fpr(y_true, y_score, fpr_target=0.05):
    """Share of frauds caught when at most `fpr_target` of legitimate rows are flagged."""
    fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
    valid = np.where(fpr <= fpr_target)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def evaluate(y_true, y_score, exposure=None, review_rate=0.01, fpr_target=0.05, k=None):
    """Ranking and alert-list metrics.

    k: fixed number of alerts. If None, k = ceil(review_rate * n).
    exposure: per-row dollar exposure (e.g. proposed credit limit). If None the
    exposure fields are NaN.
    """
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    n = len(y)
    n_pos = int(y.sum())
    base_rate = y.mean()

    k = int(k) if k is not None else int(np.ceil(review_rate * n))
    top = np.argsort(-s, kind="stable")[:k]
    y_top = y[top]

    prec_k = y_top.mean() if k > 0 else 0.0
    rec_k = y_top.sum() / n_pos if n_pos > 0 else 0.0
    lift_k = prec_k / base_rate if base_rate > 0 else 0.0

    if exposure is None:
        exp_caught = exp_total = exp_pct = np.nan
    else:
        e = np.asarray(exposure, dtype=float)
        exp_caught = float(e[top][y_top == 1].sum())
        exp_total = float(e[y == 1].sum())
        exp_pct = exp_caught / exp_total if exp_total > 0 else 0.0

    return {
        "n": n,
        "n_fraud": n_pos,
        "k": k,
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "recall_at_fpr": recall_at_fpr(y, s, fpr_target),
        "precision_at_k": prec_k,
        "recall_at_k": rec_k,
        "lift_at_k": lift_k,
        "exposure_caught": exp_caught,
        "exposure_total_fraud": exp_total,
        "exposure_caught_pct": exp_pct,
    }


def paired_bootstrap(y, scores, exposure, baseline, n_boot=200, seed=0, **eval_kw):
    """Paired bootstrap: the same resampled rows are scored for every model.

    scores: dict of model name -> score array. Returns a DataFrame with the
    bootstrap mean and 95% interval per metric and model, plus the difference
    against `baseline` (Delta columns).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    e = np.asarray(exposure) if exposure is not None else None
    n = len(y)
    scores = {name: np.asarray(v) for name, v in scores.items()}

    metrics = ["pr_auc", "recall_at_k", "precision_at_k", "recall_at_fpr"]
    draws = {m: {name: [] for name in scores} for m in metrics}

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y_b = y[idx]
        e_b = e[idx] if e is not None else None
        for name, arr in scores.items():
            r = evaluate(y_b, arr[idx], e_b, **eval_kw)
            for m in metrics:
                draws[m][name].append(r[m])

    rows = []
    for m in metrics:
        base_vals = np.array(draws[m][baseline])
        for name in scores:
            vals = np.array(draws[m][name])
            row = {
                "Metric": m,
                "Model": name,
                "Mean": vals.mean(),
                "2.5%": np.percentile(vals, 2.5),
                "97.5%": np.percentile(vals, 97.5),
                "Delta Mean": np.nan,
                "Delta 2.5%": np.nan,
                "Delta 97.5%": np.nan,
            }
            if name != baseline:
                d = vals - base_vals
                row["Delta Mean"] = d.mean()
                row["Delta 2.5%"] = np.percentile(d, 2.5)
                row["Delta 97.5%"] = np.percentile(d, 97.5)
            rows.append(row)
    return pd.DataFrame(rows)
