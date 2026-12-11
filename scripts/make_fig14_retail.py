"""Fig. 14: Online Retail II freshness Delta-AP per transition (values from runs/v5_extra SUMMARY tables 19 and 26).
Usage: python make_fig14_retail.py <out_dir>"""
import shutil, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
USETEX = shutil.which("latex") is not None
plt.rcParams.update({"text.usetex": USETEX, "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "Computer Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4d4d4d", "axes.linewidth": 0.6, "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.2, "savefig.dpi": 600, "pdf.fonttype": 42})
if USETEX:
    plt.rcParams["text.latex.preamble"] = r"\usepackage{lmodern}\usepackage{amsmath}\usepackage[T1]{fontenc}"
C1, C2, C3, NEUTRAL = "#0072B2", "#D55E00", "#009E73", "#8c8c8c"
STY = {"XGBoost": (C1, "-", "o"), "CatBoost": (C2, "--", "s"), "LightGBM": (C3, "-.", "^"), "Logistic regression": (NEUTRAL, (0, (4, 1, 1, 1)), "D")}
lag1_src = ["2010-06","2010-07","2010-08","2010-09","2010-10","2010-11","2010-12","2011-01","2011-02","2011-03","2011-04","2011-05","2011-06","2011-07"]
lag1 = {  # catboost, lightgbm, logreg, xgboost
 "CatBoost":[0.0114,-0.0311,-0.0306,-0.0404,-0.0347,-0.0019,-0.0204,-0.0055,-0.0059,-0.0217,-0.0300,-0.0225,-0.0116,-0.0270],
 "LightGBM":[-0.0191,-0.0151,-0.0285,-0.0389,-0.0158,-0.0088,-0.0111,0.000174,-0.0217,-0.0181,-0.0030,-0.0207,-0.0268,-0.0206],
 "Logistic regression":[-0.0521,-0.000787,-0.0102,-0.0123,-0.0248,-0.0088,-0.0044,-0.0153,-0.0134,-0.0240,-0.0253,-0.0190,-0.0150,-0.0199],
 "XGBoost":[-0.0195,-0.0021,0.000806,-0.0323,-0.0231,-0.0081,-0.0022,-0.0143,-0.0018,-0.0220,0.0096,-0.0258,-0.0207,-0.0131]}
lag3_src = lag1_src[:12]
lag3 = {
 "CatBoost":[-0.0206,-0.0601,-0.0533,-0.0408,-0.0355,-0.0596,-0.0830,-0.0667,-0.0775,-0.0939,-0.0871,-0.0768],
 "LightGBM":[-0.0220,-0.0473,-0.0577,-0.0400,-0.0268,-0.0523,-0.0685,-0.0428,-0.0855,-0.0855,-0.0558,-0.0841],
 "Logistic regression":[-0.0675,-0.0349,-0.0605,-0.0448,-0.0352,-0.0390,-0.0329,-0.0603,-0.0681,-0.0826,-0.0940,-0.0586],
 "XGBoost":[-0.0358,-0.0716,-0.0708,-0.0857,-0.0514,-0.0603,-0.0353,-0.0715,-0.0639,-0.0867,-0.0515,-0.0654]}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, src, data, title in [(axes[0], lag1_src, lag1, "(a) One-month lag (14 transitions)"),
                             (axes[1], lag3_src, lag3, "(b) Three-month lag (12 transitions)")]:
    x = range(len(src))
    ax.axhline(0, color="#191919", lw=0.7)
    for name in ["XGBoost", "CatBoost", "LightGBM", "Logistic regression"]:
        c, ls, m = STY[name]
        ax.plot(x, data[name], color=c, ls=ls, marker=m, ms=3.2, label=name)
    ax.set_xticks(list(x)); ax.set_xticklabels([s[2:] for s in src], rotation=60, ha="right")
    ax.set_xlabel("Source month-end (yy-mm)"); ax.set_title(title, loc="left")
axes[0].set_ylabel(r"$\Delta_{\mathrm{AP}}$ (stale $-$ fresh)")
axes[0].set_ylim(-0.11, 0.02)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig(OUT / "fig14_retail_freshness.pdf"); fig.savefig(OUT / "fig14_retail_freshness.png")
print("ok")
