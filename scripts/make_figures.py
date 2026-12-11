"""Publication figures for the KKBox churn paper, regenerated from saved run outputs (no retraining).

Usage: python make_figures.py <customerchurn_root> <out_dir> [<freshness_subgroups.csv>]
Inputs: runs/study_full/*.csv|json, runs/study_full/cache/*.npz, runs/cell2cell/*, runs/study_full/study_log_run2_complete.txt
All figures share one style: serif text matching the manuscript, Okabe-Ito-like fixed categorical order,
thin marks, recessive grid, vector PDF + 600 dpi PNG.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, roc_auc_score  # noqa: E402

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FRESH_CSV = Path(sys.argv[3]) if len(sys.argv) > 3 else None
OUT.mkdir(parents=True, exist_ok=True)
SUPP = OUT / "supplement"; SUPP.mkdir(exist_ok=True)
RUN, C2C = ROOT / "runs" / "study_full", ROOT / "runs" / "cell2cell"
SEEDS = [11, 22, 33, 44, 55]
NUMBERS = {}  # derived numbers written to JSON for the manuscript

USETEX = shutil.which("latex") is not None
plt.rcParams.update({
    "text.usetex": USETEX,
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 0.6, "axes.labelcolor": "#191919",
    "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4,
    "savefig.dpi": 600, "figure.dpi": 110, "pdf.fonttype": 42, "ps.fonttype": 42,
})
if USETEX:
    plt.rcParams["text.latex.preamble"] = r"\usepackage{lmodern}\usepackage{amsmath}\usepackage[T1]{fontenc}"

# fixed categorical order (validated palette); text stays in text inks
C1, C2, C3, C4, C5, C6 = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"  # Okabe-Ito
INK, INK2, NEUTRAL, LIGHT = "#191919", "#666666", "#8c8c8c", "#d9d9d9"
MODEL_C = {"xgboost": C1, "catboost": C2, "lightgbm": C3, "ft_transformer": C6, "logreg": NEUTRAL}
MODEL_LS = {"xgboost": "-", "catboost": "--", "lightgbm": "-.", "ft_transformer": (0, (1, 1)), "logreg": (0, (4, 1, 1, 1))}
MODEL_MK = {"xgboost": "o", "catboost": "s", "lightgbm": "^", "ft_transformer": "D", "logreg": "v"}
MODEL_L = {"xgboost": "XGBoost", "catboost": "CatBoost", "lightgbm": "LightGBM", "ft_transformer": "FT-Transformer",
           "logreg": "Logistic regression"}
ORDER = ["xgboost", "catboost", "lightgbm", "ft_transformer", "logreg"]
W1, W2 = 3.5, 6.3  # single / double column width (inches)


from matplotlib.patches import Patch  # noqa: E402


LABELS = {
    "last_is_auto_renew": "Last transaction: auto-renew", "last_payment_method_id": "Last transaction: payment method",
    "last_list_price": "Last transaction: list price", "days_since_first_txn": "Days since first transaction",
    "ul_days_since_last_listen": "Days since last listening", "list_price_mean": "Mean list price",
    "last_is_cancel": "Last transaction: cancellation", "mb_tenure_days": "Membership tenure (days)",
    "days_since_last_txn": "Days since last transaction", "paid_sum": "Total amount paid",
    "auto_renew_rate": "Share of auto-renew transactions", "ul_secs_trend_30_vs_90": "Listening-time trend (30 vs 90 d)",
    "days_to_last_recorded_expiry": "Days to last recorded expiry", "ul_active_days_30d": "Active listening days (30 d)",
    "n_txn_30d": "Transactions in last 30 days", "plan_days_sum": "Total plan days",
    "days_to_max_recorded_expiry": "Days to latest recorded expiry", "ul_active_trend_7_vs_30": "Active-day trend (7 vs 30 d)",
    "ul_secs_trend_7_vs_30": "Listening-time trend (7 vs 30 d)", "days_since_last_cancel": "Days since last cancellation"}


def ftt(f):
    return LABELS.get(f, f.replace("_", r"\_") if USETEX else f)


def tex(s: str) -> str:
    return s.replace("%", r"\%").replace("&", r"\&") if USETEX else s


def panel(ax, letter):
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            fontweight="bold", color=INK)


def save(fig, name, supp=False):
    d = SUPP if supp else OUT
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(d / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)
    print("wrote", name, flush=True)


# ------------------------------------------------------------------ data
meta = np.load(RUN / "cache" / "meta.npz")
y_feb, y_mar, ret, g_mar = meta["y_feb"], meta["y_mar"], meta["returning"].astype(bool), meta["g_mar"]
idx = {k[4:]: meta[k] for k in meta.files if k.startswith("idx_")}


def preds(m):
    seeds = SEEDS if m != "logreg" else [11]
    zs = [np.load(RUN / "cache" / f"{m}_seed{s}.npz") for s in seeds]
    return (np.mean([z["pf"] for z in zs], 0).astype(float), np.mean([z["pm"] for z in zs], 0).astype(float),
            np.mean([z["ps"] for z in zs], 0).astype(float))


P = {m: preds(m) for m in ORDER}


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def platt_fit(p, y):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    return lambda q: 1 / (1 + np.exp(-(a * logit(q) + b)))


def qhat(s, alpha):
    n = len(s)
    lev = math.ceil((n + 1) * (1 - alpha)) / n
    return 1.0 if lev > 1 else float(np.quantile(s, lev, method="higher"))


def conformal(p, y, a):
    s = np.where(y == 1, 1 - p, p)
    return dict(m=qhat(s, a), c0=qhat(s[y == 0], a), c1=qhat(s[y == 1], a))


def abstain(p, c, kind):
    q0, q1 = (c["m"], c["m"]) if kind == "marginal" else (c["c0"], c["c1"])
    i0, i1 = p <= q0, (1 - p) <= q1
    return i0 ^ i1, i1 & ~i0


# ------------------------------------------------------------------ Fig 1: framework overview (flowchart)

def arrow(ax, x0, y0, x1, y1, lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color="#4d4d4d", mutation_scale=7))


def rbox(ax, x, y, w, h, text, fc, fs=7.4, ec="#7a7a7a", ls="-", bold_first=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", fc=fc, ec=ec, lw=0.6, ls=ls))
    if bold_first and "\n" in text:
        head, body = text.split("\n", 1)
        ax.text(x + w / 2, y + h * 0.78, (r"\textbf{" + head + "}") if USETEX else head, ha="center", va="center", fontsize=fs + 0.2, color=INK)
        ax.text(x + w / 2, y + h * 0.36, body, ha="center", va="center", fontsize=max(7, fs - 0.4), color=INK, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.2)


FC = ["#eaf2fc", "#fdeee5", "#e5f7f2", "#fdf3dc", "#efebfc"]
PCT = "\\%" if USETEX else "%"

# ------------------------------------------------------------------ Fig 1: simplified workflow
fig, ax = plt.subplots(figsize=(W2, 1.75))
ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")
steps = ["Official labels\nFeb and Mar\ncohorts", "Snapshots\nrecords dated\n$\\leq$ cutoff",
         "Five learners\n12 trials (LR: 6)\n5 seeds", "Decision rules\nfitted on Feb\nsubsets",
         "Freeze rules\nscore March\nonce, no refit"]
for i, t in enumerate(steps):
    x = 1 + i * 20
    rbox(ax, x, 5.5, 17.5, 15, t, FC[i], bold_first=True)
    if i < 4:
        arrow(ax, x + 17.8, 13, x + 20.2, 13)
ax.text(50, 1.8, "Paired diagnostic: the same March cohort is also scored with features frozen at the February cutoff (31 Jan)",
        ha="center", va="center", fontsize=7, color=INK2, style="italic")
save(fig, "fig01_workflow")

# ------------------------------------------------------------------ Fig 2: timeline (feature cutoffs vs outcome windows)
fig, ax = plt.subplots(figsize=(W2, 3.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
# x positions: 2015-01-01 -> 4 (axis break), 2017-01-01 -> 30, then ~22 units per month
X = {"2015-01-01": 4, "2017-01-01": 28, "2017-01-31": 44, "2017-02-28": 62, "2017-03-31": 80, "2017-04-30": 97}
ax.plot([2, 99], [40, 40], color="#4d4d4d", lw=0.8)
ax.plot([14, 15.2], [39, 41], color="#4d4d4d", lw=0.8); ax.plot([15.4, 16.6], [39, 41], color="#4d4d4d", lw=0.8)
for k, lab in [("2015-01-01", "1 Jan 2015"), ("2017-01-01", "1 Jan 2017"), ("2017-01-31", "31 Jan 2017"),
               ("2017-02-28", "28 Feb 2017"), ("2017-03-31", "31 Mar 2017"), ("2017-04-30", "30 Apr 2017")]:
    ax.plot([X[k]] * 2, [39.2, 40.8], color=INK, lw=0.8)
    ax.text(X[k], 42, lab, ha="center", va="bottom", fontsize=7, color=INK)
for k, lab, ha, dx in [("2017-01-31", "$\\tau_S$: Feb feature cutoff", "right", -0.8), ("2017-02-28", "$\\tau_T$: Mar feature cutoff", "left", 0.8)]:
    ax.plot([X[k]] * 2, [2, 38.6], color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(X[k] + dx, 36.8, lab, ha=ha, va="center", fontsize=7, color=INK2)


def bar(y, x0, x1, fc, text, hatch=None, ec="#7a7a7a"):
    if hatch:
        ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, 4.4, boxstyle="round,pad=0.1,rounding_size=0.6", fc=fc, ec="#e0b9a3", lw=0,
                                    hatch=hatch))
    ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, 4.4, boxstyle="round,pad=0.1,rounding_size=0.6", fc="none" if hatch else fc,
                                ec=ec, lw=0.6))
    ax.text((x0 + x1) / 2, y + 2.2, text, ha="center", va="center", fontsize=7, color=INK,
            bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.9) if hatch else None)


ax.text(X["2015-01-01"], 32.6, "February cohort", fontsize=7, va="center")
bar(26.5, X["2015-01-01"], X["2017-01-31"], FC[0], "features (listening: last 180 d)")
bar(26.5, X["2017-01-31"] + 0.6, X["2017-03-31"] - 0.6, FC[1], "Feb expiries + 30-day window", hatch="////")
ax.text(X["2015-01-01"], 20.6, "March cohort", fontsize=7, va="center")
bar(14.5, X["2015-01-01"], X["2017-02-28"], FC[0], "features (fresh snapshot)")
bar(14.5, X["2017-02-28"] + 0.6, X["2017-04-30"] - 0.6, FC[1], "Mar expiries + 30-day window", hatch="////")
ax.text(X["2015-01-01"], 9.6, "March cohort, stale snapshot", fontsize=7, va="center")
bar(3.5, X["2015-01-01"], X["2017-01-31"], "#f2f2f2", "features frozen at $\\tau_S$ (freshness test)")
ax.annotate("Feb outcomes not yet\ncomplete at $\\tau_T$", xy=(X["2017-02-28"] + 1, 30.6), xytext=(X["2017-02-28"] + 8, 33.6),
            fontsize=7, color=INK, arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK2), va="center")
ax.add_patch(FancyBboxPatch((70, 3.3), 28, 6.6, boxstyle="round,pad=0.2", fc="white", ec="#b3b3b3", lw=0.5))
ax.add_patch(FancyBboxPatch((71.2, 7.2), 3, 1.6, boxstyle="square,pad=0", fc=FC[0], ec="#7a7a7a", lw=0.5))
ax.text(75, 8.0, "feature window", fontsize=7, va="center")
ax.add_patch(FancyBboxPatch((71.2, 4.4), 3, 1.6, boxstyle="square,pad=0", fc=FC[1], ec="#e0b9a3", lw=0.5, hatch="////"))
ax.text(75, 5.2, "label (outcome) window", fontsize=7, va="center")
save(fig, "fig02_timeline")

# ------------------------------------------------------------------ Fig 3: exploratory analysis
psi = pd.read_csv(RUN / "E3_feature_psi.csv").sort_values("psi_feb_to_mar", ascending=False)
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw=dict(width_ratios=[1.2, 0.75, 1.0]))
ax = axes[0]
groups = [("Feb", y_feb, NEUTRAL, None), ("Mar", y_mar, C1, None), ("Mar\nret.", y_mar[ret], C1, None),
          ("Mar\nunseen", y_mar[~ret], C2, "////")]
for i, (lab, g, c, h) in enumerate(groups):
    v = g.mean() * 100
    ax.bar(i, v, color=c, width=0.64, edgecolor="white", hatch=h, lw=0.5)
    ax.text(i, v + 0.8, f"{v:.1f}{PCT}\n{len(g)/1000:,.0f}k", ha="center", va="bottom", fontsize=7, linespacing=1.1)
ax.set_xticks(range(4)); ax.set_xticklabels([g[0] for g in groups], fontsize=7)
ax.set_ylim(0, 50); ax.set_ylabel(tex("Churn rate (%)")); ax.grid(axis="x", visible=False)
panel(ax, "a")
ax = axes[1]
for j, (gk, c, h, lab) in enumerate([(0, C1, None, "Established"), (1, C2, "////", "New by\ntenure")]):
    m = g_mar == gk
    v = y_mar[m].mean() * 100
    ax.bar(j, v, color=c, width=0.55, edgecolor="white", hatch=h, lw=0.5)
    ax.text(j, v + 0.5, f"{v:.1f}{PCT}\n" + tex(f"({m.mean()*100:.0f}% IDs)"), ha="center", va="bottom", fontsize=7,
            linespacing=1.1)
ax.set_xlim(-0.6, 1.6); ax.set_xticks([0, 1]); ax.set_xticklabels(["Estab-\nlished", "New by\ntenure"], fontsize=7)
ax.set_ylim(0, 26); ax.set_ylabel(tex("March churn rate (%)")); ax.grid(axis="x", visible=False)
panel(ax, "b")
ax = axes[2]
top = psi.head(10)[::-1]
gcol = {"T": C1, "M": C3, "L": C2}; ghat = {"T": None, "M": "....", "L": "////"}
ax.barh(range(len(top)), top.psi_feb_to_mar, color=[gcol[g] for g in top.group], hatch=None, height=0.62,
        edgecolor="white")
for i, (v, g) in enumerate(zip(top.psi_feb_to_mar, top.group)):
    if ghat[g]:
        ax.barh(i, v, color="none", edgecolor="white", hatch=ghat[g], height=0.62, lw=0)
ax.set_yticks(range(len(top))); ax.set_yticklabels([ftt(f) for f in top.feature], fontsize=7)
ax.axvline(0.1, color=INK2, ls="--", lw=0.6); ax.axvline(0.25, color=INK2, ls=":", lw=0.6)
ax.text(0.095, len(top) - 0.25, "0.10", fontsize=7, color=INK2, ha="right"); ax.text(0.27, len(top) - 0.25, "0.25", fontsize=7, color=INK2, ha="left")
ax.set_ylim(-0.6, len(top) + 0.3)
ax.set_xscale("log"); ax.set_xlim(0.004, 1.5); ax.set_xlabel("PSI, Feb $\\rightarrow$ Mar snapshot (log)")
ax.legend(handles=[Patch(facecolor=gcol[g], hatch=ghat[g], edgecolor="white", label=l) for g, l in
                   [("T", "Transactions"), ("L", "Listening")]], loc="lower right", fontsize=7, handlelength=1.2)
ax.grid(axis="y", visible=False)
panel(ax, "c")
axes[0].set_position([0.05, 0.17, 0.20, 0.73]); axes[1].set_position([0.31, 0.17, 0.17, 0.73])
axes[2].set_position([0.785, 0.17, 0.20, 0.73])
save(fig, "fig03_eda")

# ------------------------------------------------------------------ Fig 4: PR curves (large all-March panel)
fig = plt.figure(figsize=(W2, 3.9))
gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.6, wspace=0.28)
axA = fig.add_subplot(gs[:, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, 1])
for ax, (name, msk), letter, big in [(axA, ("All March IDs", np.ones(len(y_mar), bool)), "a", True),
                                     (axB, ("Returning IDs", ret), "b", False), (axC, ("Unseen in February", ~ret), "c", False)]:
    for m in ORDER[::-1]:
        pm = P[m][1][msk]; yy = y_mar[msk]
        pr, rc, _ = precision_recall_curve(yy, pm)
        st_ = max(1, len(pr) // 2500)
        ax.plot(rc[::st_], pr[::st_], color=MODEL_C[m], ls=MODEL_LS[m], lw=1.2 if big else 1.0,
                label=f"{MODEL_L[m]} (AP {average_precision_score(yy, pm):.3f})")
    ax.axhline(y_mar[msk].mean(), color=INK2, ls=":", lw=0.7)
    ax.set_title(tex(f"{name} (churn {y_mar[msk].mean()*100:.1f}%)"), fontsize=7.8 if big else 7.2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Recall", fontsize=8 if big else 7)
    ax.set_ylabel("Precision", fontsize=8 if big else 7)
    if big:
        h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], loc="lower left", bbox_to_anchor=(0.0, 0.07), fontsize=7, frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    else:
        short = {"xgboost": "XGB", "catboost": "Cat", "lightgbm": "LGBM", "ft_transformer": "FT", "logreg": "LR"}
        aps = [f"{short[m]} {average_precision_score(y_mar[msk], P[m][1][msk]):.3f}" for m in ORDER]
        ax.text(0.97 if letter == "b" else 0.06, 0.95 if letter == "b" else 0.05, "AP: " + ",  ".join(aps[:2]) + "\n" + ",  ".join(aps[2:4]) + "\n" + aps[4],
                transform=ax.transAxes, ha="right" if letter == "b" else "left", va="top" if letter == "b" else "bottom", fontsize=7, color=INK, linespacing=1.1,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    panel(ax, letter)
save(fig, "fig04_pr_curves")

# ------------------------------------------------------------------ Fig 5: freshness (paired dots with bootstrap intervals)
fr = pd.read_csv(FRESH_CSV) if FRESH_CSV else None
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axes[0]
for i, m in enumerate(ORDER):
    r = fr[(fr.model == m) & (fr.subgroup == "all")].iloc[0]
    yv = len(ORDER) - 1 - i
    ax.annotate("", xy=(r.ap_stale, yv), xytext=(r.ap_fresh, yv),
                arrowprops=dict(arrowstyle="-|>", color="#a6a6a6", lw=1.4, shrinkA=4, shrinkB=4, mutation_scale=8))
    ax.scatter([r.ap_fresh], [yv], color=C1, edgecolor="white", s=40, lw=0.6, zorder=3, marker="o",
               label="Fresh features (cutoff 28 Feb 2017)" if i == 0 else None)
    ax.scatter([r.ap_stale], [yv], color="white", edgecolor=INK, s=36, lw=1.0, zorder=3, marker="s",
               label="Stale features (cutoff 31 Jan 2017)" if i == 0 else None)
    ax.text(r.ap_fresh + 0.011, yv, f"{r.ap_fresh:.3f}", va="center", fontsize=7)
    ax.text(r.ap_stale - 0.011, yv, f"{r.ap_stale:.3f}", va="center", ha="right", fontsize=7, color=INK2)
    ax.text(0.668, yv, f"$-{r.delta:.3f}$\n$[{-r.ci_hi:.3f},\\ {-r.ci_lo:.3f}]$", va="center", fontsize=7, color=INK, linespacing=1.0)
ax.text(0.668, len(ORDER) - 0.35, "Change [95\\% CI]" if USETEX else "Change [95% CI]", fontsize=7, color=INK2)
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([MODEL_L[m] for m in ORDER[::-1]], fontsize=7)
ax.set_xlim(0.34, 0.72); ax.set_ylim(-0.6, len(ORDER) + 0.05)
ax.set_xlabel("Average precision on the same March cohort"); ax.grid(axis="y", visible=False)
ax.set_xticks([0.4, 0.5, 0.6])
panel(ax, "a")
ax = axes[1]
subs = [("returning", "Returning IDs"), ("unseen", "Unseen in Feb"), ("established", "Established (tenure)"),
        ("new_by_tenure", "New by tenure")]
for i, (k, lab) in enumerate(subs):
    r = fr[(fr.model == "xgboost") & (fr.subgroup == k)].iloc[0]
    yv = len(subs) - 1 - i
    ax.annotate("", xy=(r.ap_stale, yv), xytext=(r.ap_fresh, yv),
                arrowprops=dict(arrowstyle="-|>", color="#a6a6a6", lw=1.4, shrinkA=4, shrinkB=4, mutation_scale=8))
    ax.scatter([r.ap_fresh], [yv], color=C1, edgecolor="white", s=40, lw=0.6, zorder=3)
    ax.scatter([r.ap_stale], [yv], color="white", edgecolor=INK, s=36, lw=1.0, zorder=3, marker="s")
    ax.text(r.ap_fresh + 0.012, yv + 0.22, f"{r.ap_fresh:.3f}", va="center", fontsize=7)
    ax.text(r.ap_stale - 0.012, yv + 0.22, f"{r.ap_stale:.3f}", va="center", ha="right", fontsize=7, color=INK2)
    dl = (r"$\approx 0$" if abs(r.delta) < 0.0005 else (f"$-{r.delta:.3f}$" if r.delta > 0 else f"$+{-r.delta:.3f}$"))
    ax.text((r.ap_fresh + r.ap_stale) / 2, yv - 0.32, dl + f" $[{-r.ci_hi:.3f},\\ {-r.ci_lo:.3f}]$", ha="center", va="center", fontsize=7, color=INK)
ax.set_yticks(range(len(subs))); ax.set_yticklabels([s[1] for s in subs[::-1]], fontsize=7)
ax.set_xlim(-0.12, 1.0); ax.set_xticks([0, 0.25, 0.5, 0.75]); ax.set_ylim(-0.7, len(subs) - 0.3); ax.grid(axis="y", visible=False)
ax.set_xlabel("XGBoost average precision within subgroup"); ax.set_title("XGBoost by subgroup", fontsize=7.6)
panel(ax, "b")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.92))
save(fig, "fig05_freshness")

# ------------------------------------------------------------------ Fig 6: SHAP (readable labels)
sh = pd.read_csv(RUN / "E5_shap_importance.csv").head(15)[::-1]
gc = {"T": C1, "M": C3, "L": C2}; gh = {"T": None, "M": "....", "L": "////"}
fig, ax = plt.subplots(figsize=(W1 + 0.9, 3.2))
for i, (v, g) in enumerate(zip(sh.mean_abs_shap, sh.group)):
    ax.barh(i, v, color=gc[g], height=0.66, edgecolor="white", hatch=gh[g], lw=0.4)
    ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=7, color=INK2)
ax.set_yticks(range(len(sh))); ax.set_yticklabels([ftt(f) for f in sh.feature], fontsize=7)
ax.set_xlabel("Mean $|$SHAP$|$ (log-odds), 50,000 March IDs")
ax.legend(handles=[Patch(facecolor=gc[g], hatch=gh[g], edgecolor="white", label=l) for g, l in
                   [("T", "Transactions (T)"), ("L", "Listening logs (L)"), ("M", "Members (M)")]], loc="lower right", fontsize=7)
ax.grid(axis="y", visible=False); ax.set_xlim(0, sh.mean_abs_shap.max() * 1.15)
save(fig, "fig06_shap")

# ------------------------------------------------------------------ Fig 7: calibration (enlarged, histogram strips)
pf_x, pm_x, _ = P["xgboost"]
pl = platt_fit(pf_x[idx["calib"]], y_feb[idx["calib"]])
pf_c, pm_c = pl(pf_x), pl(pm_x)
fig = plt.figure(figsize=(W2, 3.35))
gs = fig.add_gridspec(2, 3, height_ratios=[4, 0.85], hspace=0.08, wspace=0.16)
for j, (name, p, yy) in enumerate([("February holdout", pf_c[idx["conformal"]], y_feb[idx["conformal"]]),
                                   ("March, returning IDs", pm_c[ret], y_mar[ret]),
                                   ("March, unseen in February", pm_c[~ret], y_mar[~ret])]):
    ax = fig.add_subplot(gs[0, j]); axh = fig.add_subplot(gs[1, j], sharex=ax)
    q = np.unique(np.quantile(p, np.linspace(0, 1, 16)))
    k = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
    bins = [b for b in range(len(q) - 1) if (k == b).any()]
    mp = np.array([p[k == b].mean() for b in bins]); my = np.array([yy[k == b].mean() for b in bins])
    nb = np.array([(k == b).sum() for b in bins]); se = np.sqrt(np.clip(my * (1 - my), 1e-9, None) / nb)
    ax.plot([0, 1], [0, 1], color=INK2, ls=":", lw=0.8)
    ax.errorbar(mp, my, yerr=1.96 * se, fmt="o-", ms=3.2, color=C1, lw=1.2, capsize=0, elinewidth=0.8, mec="white", mew=0.4)
    ece = sum(np.mean(k == b) * abs(p[k == b].mean() - yy[k == b].mean()) for b in bins)
    ax.set_title(f"{name}\nquantile-bin ECE = {ece:.3f}", fontsize=7.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.tick_params(labelbottom=False)
    if j == 0:
        ax.set_ylabel("Observed churn rate")
    else:
        ax.tick_params(labelleft=False)
    axh.hist(p, bins=50, range=(0, 1), color=NEUTRAL, lw=0); axh.set_yscale("log"); axh.set_yticks([])
    axh.yaxis.set_minor_locator(mt.NullLocator()); axh.grid(False); axh.set_xlabel("Predicted probability")
    axh.set_xticks([0, 0.25, 0.5, 0.75, 1]); axh.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axh.spines["left"].set_visible(False)
    panel(ax, "abc"[j])
save(fig, "fig07_calibration")

# ------------------------------------------------------------------ Fig 8: label-shift estimates (off-scale marked)
info = json.loads((C2C / "E9_info.json").read_text())
summ = json.loads((RUN / "study_summary.json").read_text())
rows = [("KKBox, all IDs", summ["label_shift"]["pi_src"], summ["label_shift"]["pi_tgt_em"], summ["label_shift"]["pi_tgt_true"]),
        ("KKBox, established", None, summ["saga"]["pi_tgt_em"]["0"], summ["saga"]["pi_tgt_true"]["0"]),
        ("KKBox, new by tenure", None, summ["saga"]["pi_tgt_em"]["1"], summ["saga"]["pi_tgt_true"]["1"]),
        ("Cell2Cell, random split", info["iid"]["pi_src"], info["iid"]["pi_target_em"], info["iid"]["pi_target_true"]),
        ("Cell2Cell, tenure split", info["shift_tenure"]["pi_src"], info["shift_tenure"]["pi_target_em"],
         info["shift_tenure"]["pi_target_true"])]
fig, ax = plt.subplots(figsize=(W1 + 1.0, 2.4))
yy = np.arange(len(rows))[::-1]; XMAX = 0.45
for i, (yv, (lab, src, em, tru)) in enumerate(zip(yy, rows)):
    off = em > XMAX - 0.02
    emp = XMAX - 0.01 if off else em
    ax.plot([emp, tru], [yv, yv], color=LIGHT, lw=3, solid_capstyle="round", zorder=1)
    if src is not None:
        ax.scatter([src], [yv], marker="x", s=20, color=INK2, lw=0.9, zorder=3, label="Source rate" if i == 0 else None)
    ax.scatter([tru], [yv], color=INK, marker="|", s=170, lw=1.5, zorder=3, label="Observed target rate" if i == 0 else None)
    ax.scatter([emp], [yv], color=C2, s=44 if off else 32, marker=">" if off else "o", edgecolor=INK if off else "white",
               lw=0.5, zorder=4, label="EM estimate" if i == 0 else None)
    if off:
        ax.text(emp - 0.012, yv + 0.38, tex(f"EM estimate = {em*100:.0f}% (off scale)"), ha="right", fontsize=7, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
ax.set_xlim(0, XMAX); ax.set_ylim(-0.6, len(rows) - 0.2)
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: tex(f"{v*100:.0f}%")))
ax.set_xlabel("Churn rate in the target period or segment")
ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, fontsize=7); ax.grid(axis="y", visible=False)
save(fig, "fig08_label_shift")

# ------------------------------------------------------------------ Fig 9: decision coverage vs selective risk / churners flagged
alpha_grid = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3]
cf = idx["conformal"]
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7))
conf = np.maximum(pm_c, 1 - pm_c); o = np.argsort(-conf, kind="stable")
err = ((pm_c >= 0.5).astype(int) != y_mar)[o]; kk = np.arange(1, len(o) + 1)
ycs = (y_mar[o] == 1) & (pm_c[o] >= 0.5)
axes[0].plot((kk / len(o))[::300], (np.cumsum(err) / kk)[::300], color=NEUTRAL, lw=1.3, ls="-", label="Confidence abstention (sweep)")
axes[1].plot((kk / len(o))[::300], (np.cumsum(ycs) / y_mar.sum())[::300], color=NEUTRAL, lw=1.3)
for kind, col, mk, ls, lab in [("marginal", C2, "o", "--", "Marginal conformal ($\\alpha$ grid)"),
                               ("mondrian", C1, "s", "-", "Class-conditional conformal ($\\alpha$ grid)")]:
    pts = []
    for a in alpha_grid:
        c = conformal(pf_c[cf], y_feb[cf], a)
        d, yh = abstain(pm_c, c, kind)
        pts.append((d.mean(), (yh[d].astype(int) != y_mar[d]).mean(), ((yh == 1) & d & (y_mar == 1)).sum() / y_mar.sum()))
    pts = np.array(pts); i10 = alpha_grid.index(0.1)
    axes[0].plot(pts[:, 0], pts[:, 1], marker=mk, ms=3.6, color=col, ls=ls, lw=1, mec="white", mew=0.4, label=lab)
    axes[1].plot(pts[:, 0], pts[:, 2], marker=mk, ms=3.6, color=col, ls=ls, lw=1, mec="white", mew=0.4)
    if kind == "mondrian":
        for axx, yi in [(axes[0], 1), (axes[1], 2)]:
            for j, dx, dy in [(0, 4, -9), (len(alpha_grid) - 1, 4, -9)]:
                axx.annotate(f"$\\alpha$={alpha_grid[j]:.2f}", (pts[j, 0], pts[j, yi]), xytext=(dx, dy),
                             textcoords="offset points", fontsize=7, color=INK2)
    for axx, yi in [(axes[0], 1), (axes[1], 2)]:
        axx.annotate("$\\alpha$=0.10", (pts[i10, 0], pts[i10, yi]), xytext=(-30 if kind == "mondrian" else -10, 6 if kind == "mondrian" else 8),
                     textcoords="offset points", fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2))
for axx in axes:
    axx.set_xlabel("Decision coverage (share of March IDs decided)"); axx.set_xlim(0, 1.01)
axes[0].set_ylabel("Selective risk (error rate among decided)"); axes[0].set_ylim(0, 0.2)
axes[0].legend(loc="upper left", fontsize=7)
axes[1].set_ylabel("Churners flagged / all March churners"); axes[1].set_ylim(0, 1.0)
panel(axes[0], "a"); panel(axes[1], "b")
fig.tight_layout(w_pad=1.5)
save(fig, "fig09_risk_coverage")

# ------------------------------------------------------------------ Fig 10: prediction-set coverage vs target
e8 = pd.read_csv(RUN / "E8a_strong_baselines.csv")
e8x = e8[(e8.model == "xgboost") & (e8.rule == "SAGA") & (e8.saga_rule == "conformal")]
cov = pd.read_csv(C2C / "E9_coverage.csv")
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.8))
ax = axes[0]
ax.plot([0.5, 1], [0.5, 1], color=INK2, ls=":", lw=0.7)
ax.scatter(1 - e8x.alpha1, e8x.march_cov_class1, color=C2, s=22, edgecolor=INK, lw=0.4, label="Churners", zorder=3)
ax.scatter(1 - e8x.alpha0, e8x.march_cov_class0, color=C1, s=22, marker="s", edgecolor="white", lw=0.4, label="Non-churners", zorder=3)
ax.set_xlim(0.5, 1.01); ax.set_ylim(0.5, 1.01); ax.set_aspect("equal")
ax.set_xlabel("Target class coverage $1-\\alpha_y$ (set on Feb)"); ax.set_ylabel("Observed March set coverage")
ax.text(0.80, 0.58, "below diagonal:\nunder-coverage", fontsize=7, color=INK2)
ax.set_title("KKBox, levels chosen by CAC (XGBoost)", fontsize=7.6, pad=8); ax.legend(loc="upper left", fontsize=7)
ax.text(-0.24, 1.04, "(a)", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold", color=INK)
ax = axes[1]
mond = cov[cov.rule.str.startswith("mondrian")]
xx = np.arange(len(mond))
ax.bar(xx - 0.19, mond.coverage_non_churners, width=0.36, color=C1, label="Non-churners", edgecolor="white")
ax.bar(xx + 0.19, mond.coverage_churners, width=0.36, color=C2, label="Churners", edgecolor="white", hatch="////", lw=0.4)
ax.axhline(0.9, color=INK, ls="--", lw=0.7, label="Target 0.90")
for i, (a, b2) in enumerate(zip(mond.coverage_non_churners, mond.coverage_churners)):
    ax.text(i - 0.19, a + 0.025, f"{a:.3f}", ha="center", fontsize=7); ax.text(i + 0.19, b2 + 0.025, f"{b2:.3f}", ha="center", fontsize=7)
ax.set_xticks(xx); ax.set_xticklabels(["Random split", "Tenure split"][:len(mond)]); ax.set_ylim(0, 1.12); ax.set_xlim(-0.6, len(mond) - 0.4)
ax.set_ylabel("Prediction-set coverage by class"); ax.grid(axis="x", visible=False)
ax.set_title("Cell2Cell, class-conditional conformal $\\alpha$ = 0.10", fontsize=7.6, pad=8)
ax.legend(loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.36))
panel(ax, "b")
fig.tight_layout(w_pad=1.5)
save(fig, "fig10_coverage")

# ------------------------------------------------------------------ Fig 11: cost curves with review-all reference
e7 = pd.read_csv(RUN / "E7_saga_costs.csv")
rules = [("SAGA", "CAC", C1, "-", "o", e7),
         ("Chow reject rule (calibrated p)", "Chow reject rule", C2, "--", "s", e8),
         ("cost-optimal threshold, no abstention", "Cost-optimal threshold", C3, "-.", "^", e7),
         ("label Mondrian conformal (alpha 0.1)", "Class-cond. conformal, $\\alpha$=0.10", C6, (0, (1, 1)), "D", e7),
         ("marginal conformal (alpha 0.1)", "Marginal conformal, $\\alpha$=0.10", NEUTRAL, (0, (4, 1, 1, 1)), "v", e7)]
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.6), sharey=True)
for j, (ax, c_abs) in enumerate(zip(axes, [0.25, 0.5, 1.0])):
    for key, lab, col, ls, mk, df in rules:
        t = df[(df.model == "xgboost") & (df.c_abs == c_abs) & (df.rule == key)].sort_values("c_fn")
        ax.plot(t.c_fn, t.march_cost, color=col, ls=ls, lw=1.3, marker=mk, ms=3.4, mec="white", mew=0.3, label=lab)
    ax.axhline(c_abs, color=INK, lw=0.9, ls=(0, (6, 2)), label="Review all (cost = $c_{\\mathrm{abs}}$)")
    ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["2", "5", "10", "20"])
    ax.xaxis.set_minor_locator(mt.NullLocator()); ax.set_ylim(0, 1.05)
    ax.set_title(f"$c_{{\\mathrm{{abs}}}}$ = {c_abs}", fontsize=8); ax.set_xlabel("$c_{\\mathrm{FN}}$ ($c_{\\mathrm{FP}}$ = 1)")
    panel(ax, "abc"[j])
axes[0].set_ylabel("Mean March cost per subscriber")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.13))
fig.tight_layout(w_pad=0.8)
save(fig, "fig11_cost_curves")

# ------------------------------------------------------------------ Fig 12: CAC minus Chow, paired bootstrap intervals
ch = e8[e8.rule.str.startswith("Chow")]
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.4), sharey=True)
off = {"xgboost": -0.18, "catboost": 0.0, "lightgbm": 0.18}
for j, (ax, c_abs) in enumerate(zip(axes, [0.25, 0.5, 1.0])):
    ax.axhline(0, color=INK, lw=0.7)
    for m in ["xgboost", "catboost", "lightgbm"]:
        t = ch[(ch.model == m) & (ch.c_abs == c_abs)].sort_values("c_fn")
        xpos = np.arange(len(t)) + off[m]
        ax.errorbar(xpos, t.saga_minus_rule, yerr=[t.saga_minus_rule - t.ci95_low, t.ci95_high - t.saga_minus_rule],
                    fmt=MODEL_MK[m], ms=3.6, color=MODEL_C[m], mec="white" if m != "lightgbm" else INK, mew=0.4,
                    elinewidth=0.9, capsize=1.5, ls="none", label=MODEL_L[m])
    ax.set_xticks(range(4)); ax.set_xticklabels(["2", "5", "10", "20"]); ax.set_xlim(-0.5, 3.5)
    ax.set_title(f"$c_{{\\mathrm{{abs}}}}$ = {c_abs}", fontsize=8); ax.set_xlabel("$c_{\\mathrm{FN}}$ ($c_{\\mathrm{FP}}$ = 1)")
    ax.grid(axis="x", visible=False)
    panel(ax, "abc"[j])
axes[0].set_ylabel("Cost difference CAC $-$ Chow\n(per subscriber)")
axes[0].text(0.03, 0.04, "below zero: CAC cheaper", transform=axes[0].transAxes, fontsize=7, color=INK2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(w_pad=0.8)
save(fig, "fig12_cac_minus_chow")

# ------------------------------------------------------------------ Fig 13: Cell2Cell costs with review-all reference
c9 = pd.read_csv(C2C / "E9_decision_costs.csv")
show = [("CAC (cost-aware class-wise conformal)", "CAC", C1, "-", "o"), ("Chow reject rule", "Chow reject rule", C2, "--", "s"),
        ("cost-optimal threshold", "Cost-optimal threshold", C3, "-.", "^"),
        ("class-conditional conformal alpha 0.1", "Class-cond. conformal, $\\alpha$=0.10", C6, (0, (1, 1)), "D")]
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
for j, (ax, d) in enumerate(zip(axes, ["iid", "shift_tenure"])):
    for key, lab, col, ls, mk in show:
        t = c9[(c9.design == d) & (c9.c_abs == 0.5) & (c9.rule == key)].sort_values("c_fn")
        ax.plot(t.c_fn, t.cost, color=col, ls=ls, marker=mk, ms=3.4, lw=1.3, mec="white", mew=0.3, label=lab)
    ax.axhline(0.5, color=INK, lw=0.9, ls=(0, (6, 2)), label="Review all (cost 0.50)")
    ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["2", "5", "10", "20"])
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.set_title(("Random split" if d == "iid" else "Tenure split") + ", $c_{\\mathrm{abs}}$ = 0.5", fontsize=8)
    ax.set_xlabel("$c_{\\mathrm{FN}}$ ($c_{\\mathrm{FP}}$ = 1)")
    panel(ax, "ab"[j])
axes[0].set_ylabel("Mean target cost per customer")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.13))
fig.tight_layout(w_pad=1.2)
save(fig, "fig13_cell2cell_costs")

# ================================================================== Supplementary figures
# S1: tuning trials and FT epochs
tr = pd.read_csv(RUN / "E2_tuning_trials.csv")
log_txt = (RUN / "study_log_run2_complete.txt").read_text(errors="ignore").splitlines()
ep = []
for ln in log_txt:
    mm = re.match(r"\[\s*([\d.]+)s\]\s+FT-Transformer epoch (\d+): valid log loss ([\d.]+)", ln)
    if mm and float(mm.group(1)) < 8000:
        ep.append((float(mm.group(1)), int(mm.group(2)), float(mm.group(3))))
ep.sort(); curves, cur = [], []
for t, e, v in ep:
    if e == 0 and cur:
        curves.append(cur); cur = []
    cur.append((e, v))
if cur:
    curves.append(cur)
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6))
ax = axes[0]
for m in ORDER:
    t = tr[tr.model == m].sort_values("trial")
    ax.plot(t.trial + 1, t.valid_logloss, ls="none", marker=MODEL_MK[m], ms=3, mfc="none", mec=MODEL_C[m], mew=0.6)
    ax.plot(t.trial + 1, np.minimum.accumulate(t.valid_logloss.values), color=MODEL_C[m], ls=MODEL_LS[m], lw=1.3, label=MODEL_L[m])
ax.set_xlabel("Random-search trial"); ax.set_ylabel("Inner-validation log loss"); ax.set_xticks([1, 3, 6, 9, 12])
ax.set_ylim(0.1450, 0.1575); ax.legend(loc="upper right", fontsize=7)
ax.text(0.02, 0.97, "lines: best so far; open markers: each trial\nlogistic regression: 6 trials", transform=ax.transAxes,
        fontsize=7, color=INK2, va="top")
panel(ax, "a")
ax = axes[1]
for i, c in enumerate(curves[:5]):
    e, v = zip(*c); col = [C1, C2, C3, C4, C6][i]; mk = "osD^v"[i]
    ax.plot(np.array(e) + 1, v, color=col, marker=mk, ms=2.8, lw=1.1, label=f"seed {SEEDS[i]}")
ax.set_xlabel("Epoch"); ax.set_ylabel("FT-Transformer validation log loss"); ax.set_xticks(range(1, 11))
ax.legend(loc="upper right", fontsize=7, ncol=2)
panel(ax, "b")
fig.tight_layout(w_pad=1.5)
save(fig, "figS1_training", supp=True)

# S2: ROC
fig, ax = plt.subplots(figsize=(W1, W1))
for m in ORDER[::-1]:
    fpr, tpr, _ = roc_curve(y_mar, P[m][1]); st_ = max(1, len(fpr) // 2500)
    ax.plot(fpr[::st_], tpr[::st_], color=MODEL_C[m], ls=MODEL_LS[m], lw=1.1, label=f"{MODEL_L[m]} ({roc_auc_score(y_mar, P[m][1]):.3f})")
ax.plot([0, 1], [0, 1], color=INK2, ls=":", lw=0.7); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], loc="lower right", fontsize=7, title="ROC-AUC", title_fontsize=7)
save(fig, "figS2_roc", supp=True)

# S3: confusion matrices at Feb-selected F1 threshold
sel = idx["thresh"]


def f1_threshold(yv, s_):
    pr, rc, th = precision_recall_curve(yv, s_)
    f1 = np.where(pr[:-1] + rc[:-1] > 0, 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-300), 0)
    return float(th[int(np.argmax(f1))])


CM = {}
for m in ORDER:
    t = f1_threshold(y_feb[sel], P[m][0][sel]); yh = (P[m][1] >= t).astype(int)
    CM[m] = dict(threshold=t, tp=int(((yh == 1) & (y_mar == 1)).sum()), fp=int(((yh == 1) & (y_mar == 0)).sum()),
                 fn=int(((yh == 0) & (y_mar == 1)).sum()), tn=int(((yh == 0) & (y_mar == 0)).sum()))
NUMBERS["confusion"] = CM
fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.78, 2.5))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe2f8", C1, "#0d3f7a"])
for j, (ax, m) in enumerate(zip(axes, ["xgboost", "logreg"])):
    c = CM[m]; mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]]); rown = mat / mat.sum(1, keepdims=True)
    ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
    for a in range(2):
        for bb in range(2):
            ax.text(bb, a, f"{mat[a, bb]:,}\n" + tex(f"({rown[a, bb]*100:.1f}%)"), ha="center", va="center", fontsize=7.2,
                    color="white" if rown[a, bb] > 0.55 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Stay", "Churn"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Stay", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Observed"); ax.grid(False)
    [s_.set_visible(False) for s_ in ax.spines.values()]
    ax.set_title(f"{MODEL_L[m]} ($t$ = {c['threshold']:.3f})", fontsize=8); panel(ax, "ab"[j])
fig.tight_layout(w_pad=2)
save(fig, "figS3_confusion", supp=True)

# S4: average ranks (descriptive; no significance band)
rule_map = {"SAGA": "CAC", "Chow reject rule (calibrated p)": "Chow reject rule",
            "cost-tuned two-threshold rule": "Two-threshold rule", "cost-optimal threshold, no abstention": "Cost-optimal threshold",
            "F1-tuned threshold, no abstention": "F1-tuned threshold", "threshold 0.5, no abstention": "Threshold 0.5",
            "label Mondrian conformal (alpha 0.1)": "Class-cond. conformal", "marginal conformal (alpha 0.1)": "Marginal conformal",
            "label-shift weighted conformal (P&R 2021)": "Shift-weighted conformal",
            "confidence abstention (matched coverage)": "Confidence abstention"}
a_ = e7[e7.rule.isin(rule_map)][["model", "c_fn", "c_abs", "rule", "march_cost"]]
b_ = e8[e8.rule.isin(["Chow reject rule (calibrated p)", "cost-tuned two-threshold rule"])][["model", "c_fn", "c_abs", "rule", "march_cost"]]
allc = pd.concat([a_, b_]); allc["rule"] = allc.rule.map(rule_map)
wide = allc.pivot_table(index=["model", "c_fn", "c_abs"], columns="rule", values="march_cost")
avg = wide.rank(axis=1, method="average").mean().sort_values()
wins = (wide.rank(axis=1, method="min") == 1).sum()
NUMBERS["avg_rank"] = avg.to_dict(); NUMBERS["n_best"] = wins.to_dict()
fig, ax = plt.subplots(figsize=(W1 + 0.8, 2.6))
yv = np.arange(len(avg))[::-1]
for yy_, (r, v) in zip(yv, avg.items()):
    col = C1 if r == "CAC" else (C2 if r == "Chow reject rule" else NEUTRAL)
    ax.plot([1, v], [yy_, yy_], color=LIGHT, lw=1); ax.scatter([v], [yy_], color=col, s=30, zorder=3, edgecolor="white", lw=0.5)
    ax.text(v + 0.15, yy_, f"{v:.2f}", va="center", fontsize=7, color=INK2)
ax.set_yticks(yv); ax.set_yticklabels(list(avg.index), fontsize=7); ax.set_xlim(1, 10.5)
ax.set_xlabel("Average rank by March cost over 36 settings (1 = cheapest)"); ax.grid(axis="y", visible=False)
save(fig, "figS4_ranks", supp=True)

# S5: computational cost
evs = []
for ln in log_txt:
    mm = re.match(r"\[\s*([\d.]+)s\]\s+(\w+) seed (\d+): March AP", ln)
    if mm:
        evs.append((float(mm.group(1)), mm.group(2), int(mm.group(3))))
seq = sorted([e for e in evs if e[1] != "ft_transformer" and e[0] < 2100]); prev = 46.3; seed_times = {}
for t, m, s_ in seq:
    seed_times.setdefault(m, []).append(t - prev); prev = t
ft = sorted({(t, s_) for t, m, s_ in evs if m == "ft_transformer" and t > 8000})
seed_times["ft_transformer"] = [b[0] - a[0] for a, b in zip(ft[:-1], ft[1:])]
trs = tr.groupby("model").seconds.agg(["mean", "std"])
NUMBERS["refit_seconds"] = {m: float(np.median(v)) for m, v in seed_times.items()}
NUMBERS["trial_seconds"] = {m: float(trs.loc[m, "mean"]) for m in trs.index}
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3))
for j, (ax, vals, title) in enumerate([(axes[0], {m: trs.loc[m, "mean"] for m in ORDER}, "Mean time per tuning trial (200,000 rows)"),
                                       (axes[1], {m: float(np.median(seed_times[m])) for m in ORDER}, "Median refit + scoring time per seed")]):
    yv = np.arange(len(ORDER))[::-1]
    ax.barh(yv, [vals[m] for m in ORDER], color=[MODEL_C[m] for m in ORDER], height=0.6, edgecolor="white")
    for yy_, m in zip(yv, ORDER):
        ax.text(vals[m] * 1.08, yy_, f"{vals[m]:,.0f} s" if vals[m] >= 10 else f"{vals[m]:.1f} s", va="center", fontsize=7)
    ax.set_xscale("log"); ax.set_xlim(1, 6e3 if j else 1.5e3); ax.set_yticks(yv); ax.set_yticklabels([MODEL_L[m] for m in ORDER], fontsize=7)
    ax.set_xlabel("Seconds (log scale)"); ax.set_title(title, fontsize=7.6); ax.grid(axis="y", visible=False); panel(ax, "ab"[j])
fig.tight_layout(w_pad=1.5)
save(fig, "figS5_compute", supp=True)

(OUT / "derived_numbers_v3.json").write_text(json.dumps(NUMBERS, indent=2, default=float))
print("usetex", USETEX)
