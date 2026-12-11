"""March plots: precision-recall, calibration, risk-coverage."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from .metrics import ece  # noqa: E402
from .modeling import abstain_conformal  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"logreg": "#257de0", "lgb_single": "#f47230", "lgb_ensemble_raw": "#00b894", "lgb_ensemble_platt": "#6a4ce2"}
LABEL = {"logreg": "Logistic regression", "lgb_single": "LightGBM (single)", "lgb_ensemble_raw": "LightGBM ensemble (raw)",
         "lgb_ensemble_platt": "LightGBM ensemble (Platt)", "baseline_prevalence": "Prevalence baseline"}
plt.rcParams.update({"axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "legend.frameon": False, "text.color": INK})


def pr_plot(path, y, S, sub):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for m in ["logreg", "lgb_single", "lgb_ensemble_raw"]:
        pr, rc, _ = precision_recall_curve(y, S[m])
        ax.plot(rc, pr, color=SERIES[m], lw=2, label=f"{LABEL[m]} (AP {average_precision_score(y, S[m]):.3f})")
    ax.axhline(y.mean(), color=INK2, lw=1.2, ls="--", label=f"{LABEL['baseline_prevalence']} (AP {y.mean():.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall\n" + sub, loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.text(0.01, 0.01, "Platt scaling is monotone, so the calibrated ensemble has the same PR curve as the raw ensemble.",
            transform=ax.transAxes, fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def calibration_plot(path, y, S, groups, ece_bins, sub):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (gname, gm) in zip(axes, [("all March IDs", groups["all"]), ("unseen March IDs", groups["unseen_ids"])]):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
        for m in ["logreg", "lgb_ensemble_raw", "lgb_ensemble_platt"]:
            if gm.sum() < 20:
                continue
            p, yy = S[m][gm], y[gm]
            q = np.unique(np.quantile(p, np.linspace(0, 1, 21)))
            if len(q) < 2:
                continue
            k = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
            mp = np.array([p[k == b].mean() for b in range(len(q) - 1) if (k == b).any()])
            my = np.array([yy[k == b].mean() for b in range(len(q) - 1) if (k == b).any()])
            ax.plot(mp, my, color=SERIES[m], lw=2, marker="o", ms=4, label=f"{LABEL[m]} (ECE {ece(yy, p, ece_bins):.3f})")
        ax.set_xlabel("Mean predicted churn probability (quantile bins)"); ax.set_ylabel("Observed churn rate")
        ax.set_title(f"Calibration, {gname}", loc="left", fontsize=10); ax.legend(loc="upper left", fontsize=8.5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.suptitle(sub, x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def risk_coverage_curve(y, p):
    conf = np.maximum(p, 1 - p)
    order = np.argsort(-conf, kind="stable")
    err = ((p >= 0.5).astype(int) != y)[order]
    k = np.arange(1, len(y) + 1)
    cov, risk = k / len(y), np.cumsum(err) / k
    step = max(1, len(y) // 2000)
    return cov[::step], risk[::step]


def risk_coverage_plot(path, y, p, conformal: dict, frozen_points: dict, sub):
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    cov, risk = risk_coverage_curve(y, p)
    ax.plot(cov, risk, color=SERIES["lgb_ensemble_platt"], lw=2, label="Confidence abstention (sweep of tau)")
    for kind, col, mk in [("marginal", "#f47230", "o"), ("mondrian", "#257de0", "s")]:
        pts = []
        for a in sorted(conformal):
            dec, yh, _, _ = abstain_conformal(p, conformal[a], kind)
            if dec.any():
                pts.append((dec.mean(), (yh[dec].astype(int) != y[dec]).mean()))
        if pts:
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1, marker=mk, ms=8, label=f"Split conformal, {kind} (alpha grid)")
    for (rule, (c_, r_)), mk, sz in zip(frozen_points.items(), ["*", "X"], [320, 90]):
        if np.isfinite(c_) and np.isfinite(r_):
            ax.scatter([c_], [r_], s=sz, marker=mk, color=INK if mk == "X" else "#f2a600", zorder=5,
                       edgecolor="white", linewidth=1.2, label=f"Frozen Feb choice: {rule}")
    ax.set_xlabel("Singleton decision coverage (share of March IDs decided)")
    ax.set_ylabel("Selective risk (error rate among decided)")
    ax.set_title("Risk-coverage, calibrated ensemble\n" + sub, loc="left", fontsize=10)
    ax.set_xlim(0, 1.01); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
