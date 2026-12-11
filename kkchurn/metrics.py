"""Probability, decision and abstention metrics; paired bootstrap within March."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, log_loss, roc_auc_score

from .modeling import eps_clip


def ece(y, p, bins):
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def prob_metrics(y, p, ece_bins):
    out = dict(n=int(len(y)), prevalence=float(y.mean()) if len(y) else np.nan)
    two = len(np.unique(y)) == 2
    out["average_precision"] = float(average_precision_score(y, p)) if two else np.nan
    out["roc_auc"] = float(roc_auc_score(y, p)) if two else np.nan
    out["log_loss"] = float(log_loss(y, eps_clip(p), labels=[0, 1])) if len(y) else np.nan
    out["brier"] = float(brier_score_loss(y, p)) if len(y) else np.nan
    out["ece"] = ece(y, p, ece_bins) if len(y) else np.nan
    return out


def decision_metrics(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(n=int(len(y)), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), precision=float(prec),
                recall=float(rec), f1=float(f1), predicted_positive_rate=float(np.mean(yhat)) if len(y) else np.nan)


def abstention_metrics(y, decided, yhat, inc0=None, inc1=None):
    """prediction-set coverage, singleton decision coverage and selective risk are reported separately.
    churn_recall_all_churners counts abstained churners as not caught."""
    n, churners = len(y), int(y.sum())
    d = decided
    err = yhat[d] != y[d]
    tp = int(((yhat == 1) & d & (y == 1)).sum())
    fp = int(((yhat == 1) & d & (y == 0)).sum())
    out = dict(n=int(n), singleton_decision_coverage=float(d.mean()) if n else np.nan, n_decided=int(d.sum()),
               selective_risk=float(err.mean()) if d.any() else np.nan,
               decided_precision=tp / (tp + fp) if tp + fp else 0.0,
               decided_recall=tp / int((d & (y == 1)).sum()) if (d & (y == 1)).any() else np.nan,
               churn_recall_all_churners=tp / churners if churners else np.nan,
               churner_abstention_rate=float((~d & (y == 1)).sum() / churners) if churners else np.nan,
               tp=tp, fp=fp, fn_decided=int(((yhat == 0) & d & (y == 1)).sum()),
               tn=int(((yhat == 0) & d & (y == 0)).sum()), abstained=int((~d).sum()))
    if inc0 is not None:
        covered = np.where(y == 1, inc1, inc0)
        out.update(prediction_set_coverage=float(covered.mean()),
                   prediction_set_coverage_churners=float(covered[y == 1].mean()) if churners else np.nan,
                   prediction_set_coverage_non_churners=float(covered[y == 0].mean()) if n - churners else np.nan,
                   empty_set_rate=float((~inc0 & ~inc1).mean()), two_class_set_rate=float((inc0 & inc1).mean()))
    else:
        out.update(prediction_set_coverage=np.nan, prediction_set_coverage_churners=np.nan,
                   prediction_set_coverage_non_churners=np.nan, empty_set_rate=np.nan, two_class_set_rate=np.nan)
    return out


def f1_at(y, s, t):
    return decision_metrics(y, (s >= t).astype(int))["f1"]


def paired_bootstrap(y, S, comparisons: dict, reps: int, seed: int):
    rows = []
    if reps <= 0 or len(np.unique(y)) < 2:
        return rows
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in comparisons}
    for _ in range(reps):
        ix = rng.integers(0, len(y), len(y))
        yb = y[ix]
        if len(np.unique(yb)) < 2:
            continue
        Sb = {k: v[ix] for k, v in S.items()}
        for k, fn in comparisons.items():
            draws[k].append(fn(yb, Sb))
    for k, fn in comparisons.items():
        d = np.array(draws[k])
        rows.append(dict(comparison=k, point_estimate=fn(y, S), boot_mean=d.mean(), ci95_low=np.percentile(d, 2.5),
                         ci95_high=np.percentile(d, 97.5), reps=len(d),
                         note="paired bootstrap over March customers; within-March sampling uncertainty only, "
                              "not robustness across months"))
    return rows
