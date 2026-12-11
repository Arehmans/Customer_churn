"""E7: reworked SAGA evaluation, using the cached seed-averaged predictions of run_study.py (no retraining).

SAGA (main) = global Platt on the February calibration subset + label-conditional (Mondrian) split conformal on the
February conformal subset, with class-wise miscoverage levels (alpha_0, alpha_1) chosen on the February threshold
subset to minimise expected cost c_FN*FN + c_FP*FP + c_abs*abstentions, and a no-abstention threshold rule as a
fallback candidate in the same February selection. March labels are used only for evaluation.

Ablations: conformal-only selection (no fallback), + customer groups, + groups + EM label-shift adjustment
(the original SAGA), fixed alpha 0.1/0.1. Baselines: marginal conformal, label Mondrian (alpha 0.1), label-shift
weighted conformal (Podkopaev & Ramdas 2021 with EM priors), confidence abstention matched to label Mondrian's
February coverage, threshold 0.5, F1-tuned threshold, cost-optimal threshold (February).
Paired bootstrap over March customers: within-March sampling uncertainty only.

  python run_saga.py --run-name study_full
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kkchurn import metrics as M  # noqa: E402
from kkchurn import modeling as MD  # noqa: E402
from kkchurn import saga as SG  # noqa: E402
from kkchurn.config import load_config  # noqa: E402
from kkchurn.logutil import log  # noqa: E402
from kkchurn.study import em_prior, prepare, weighted_qhat  # noqa: E402

COSTS = [(c_fn, c_abs) for c_fn in (2.0, 5.0, 10.0, 20.0) for c_abs in (0.25, 0.5, 1.0)]
C_FP = 1.0


def cost_vec(y, dec, yhat, c_fn, c_fp, c_abs):
    return (c_fn * (dec & ~yhat & (y == 1)) + c_fp * (dec & yhat & (y == 0)) + c_abs * (~dec)).astype(np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--run-name", default="study_full")
    ap.add_argument("--models", nargs="+", default=["xgboost", "catboost", "lightgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    ap.add_argument("--bootstrap-reps", type=int, default=200)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {"run_name": a.run_name})
    ctx = prepare(cfg)
    out = ctx.paths.out_dir
    from kkchurn.logutil import set_log_file
    set_log_file(out / "saga_log.txt")
    y_feb, y_mar, idx = ctx.y_feb, ctx.y_mar, ctx.idx
    import polars as pl
    g_feb = SG.group_of(ctx.feb["days_since_first_txn"].cast(pl.Float64).to_numpy())
    g_mar = SG.group_of(ctx.mar["days_since_first_txn"].cast(pl.Float64).to_numpy())
    n = len(y_mar)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float32) for _ in range(a.bootstrap_reps)])
    alpha = cfg["conformal_alpha"]
    rows, boots, fitted = [], [], []
    for model in a.models:
        zs = [np.load(out / "cache" / f"{model}_seed{s}.npz") for s in a.seeds]
        pf_raw = np.mean([z["pf"] for z in zs], axis=0)
        pm_raw = np.mean([z["pm"] for z in zs], axis=0)
        assert len(pf_raw) == len(y_feb) and len(pm_raw) == n
        sc = MD.Scorer(None, {}, None, None)
        sc.fit_platt(pf_raw[idx["calib"]], y_feb[idx["calib"]])
        pf, pm = sc.platt(pf_raw), sc.platt(pm_raw)
        cf, th = idx["conformal"], idx["thresh"]
        cal = MD.fit_conformal(pf[cf], y_feb[cf], alpha)
        fixed = {}
        d, yh, i0, i1 = MD.abstain_conformal(pm, cal, "marginal"); fixed["marginal conformal (alpha 0.1)"] = (d, yh, i0, i1)
        d, yh, i0, i1 = MD.abstain_conformal(pm, cal, "mondrian"); fixed["label Mondrian conformal (alpha 0.1)"] = (d, yh, i0, i1)
        pi_src = float(y_feb[idx["calib"]].mean()); pi_tgt = em_prior(pm, pi_src)
        s_true = np.where(y_feb[cf] == 1, 1 - pf[cf], pf[cf])
        w_cal = np.where(y_feb[cf] == 1, pi_tgt / pi_src, (1 - pi_tgt) / (1 - pi_src))
        q1 = weighted_qhat(s_true, w_cal, pi_tgt / pi_src, alpha); q0 = weighted_qhat(s_true, w_cal, (1 - pi_tgt) / (1 - pi_src), alpha)
        i1, i0 = (1 - pm) <= q1, pm <= q0
        fixed["label-shift weighted conformal (P&R 2021)"] = (i0 ^ i1, i1 & ~i0, i0, i1)
        cov_lm = float(MD.abstain_conformal(pf[cf], cal, "mondrian")[0].mean())
        tau = MD.matched_confidence_tau(pf[cf], cov_lm)
        d, yh = MD.abstain_confidence(pm, tau); fixed["confidence abstention (matched coverage)"] = (d, yh, None, None)
        fixed["threshold 0.5, no abstention"] = (np.ones(n, bool), pm >= 0.5, None, None)
        t_f1, _ = MD.f1_opt_threshold(y_feb[th], pf[th])
        fixed[f"F1-tuned threshold, no abstention"] = (np.ones(n, bool), pm >= t_f1, None, None)
        for c_fn, c_abs in COSTS:
            rules = dict(fixed)
            ths = np.linspace(0.005, 0.995, 199)
            est = [cost_vec(y_feb[th], np.ones(len(th), bool), pf[th] >= t, c_fn, C_FP, c_abs).mean() for t in ths]
            t_c = float(ths[int(np.argmin(est))])
            rules["cost-optimal threshold, no abstention"] = (np.ones(n, bool), pm >= t_c, None, None)
            variants = {
                "SAGA": SG.SAGA(False, False, True, c_fn, C_FP, c_abs, threshold_candidates=True),
                "SAGA w/o threshold fallback": SG.SAGA(False, False, True, c_fn, C_FP, c_abs),
                "SAGA + customer groups": SG.SAGA(True, False, True, c_fn, C_FP, c_abs, threshold_candidates=True),
                "SAGA + groups + EM label shift (original)": SG.SAGA(True, True, True, c_fn, C_FP, c_abs),
                "SAGA w/o cost-aware levels (alpha 0.1/0.1)": SG.SAGA(False, False, False, c_fn, C_FP, c_abs),
            }
            for name, sg in variants.items():
                sg.fit(pf_raw, y_feb, g_feb, idx["calib"], cf, th, pm_raw, g_mar)
                r = sg.predict(pm_raw, g_mar)
                rules[name] = (r["decided"], r["yhat"], r["inc0"] if sg.rule_ == "conformal" else None,
                               r["inc1"] if sg.rule_ == "conformal" else None)
                fitted.append(dict(model=model, c_fn=c_fn, c_abs=c_abs, variant=name, rule=sg.rule_,
                                   alpha0=sg.alphas_[0], alpha1=sg.alphas_[1], threshold=getattr(sg, "threshold_", None),
                                   feb_est_cost=getattr(sg, "est_cost_", None)))
            cvs = {}
            for name, (dec, yh, i0, i1) in rules.items():
                yh = yh.astype(bool)
                cv = cost_vec(y_mar, dec, yh, c_fn, C_FP, c_abs)
                cvs[name] = cv
                met = M.abstention_metrics(y_mar, dec, yh.astype(int), i0, i1)
                rows.append(dict(model=model, c_fn=c_fn, c_fp=C_FP, c_abs=c_abs, rule=name, march_cost=cv.mean(),
                                 **{k: met[k] for k in ["singleton_decision_coverage", "selective_risk", "churn_recall_all_churners",
                                                        "decided_precision", "prediction_set_coverage", "n_decided", "tp", "fp", "abstained"]}))
            ref = cvs["SAGA"]
            for name, cv in cvs.items():
                if name == "SAGA":
                    continue
                diff = ref - cv
                bd = (W @ diff) / n
                boots.append(dict(model=model, c_fn=c_fn, c_abs=c_abs, comparison=f"SAGA - {name}", cost_diff=diff.mean(),
                                  ci95_low=float(np.percentile(bd, 2.5)), ci95_high=float(np.percentile(bd, 97.5)),
                                  p_two_sided=float(min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))),
                                  saga_better=bool(np.percentile(bd, 97.5) < 0), saga_worse=bool(np.percentile(bd, 2.5) > 0),
                                  reps=a.bootstrap_reps))
            log(f"{model} c_fn={c_fn} c_abs={c_abs}: SAGA cost {ref.mean():.4f}; best other "
                f"{min((v.mean(), k) for k, v in cvs.items() if k != 'SAGA')}")
    res = pd.DataFrame(rows); res.to_csv(out / "E7_saga_costs.csv", index=False)
    bt = pd.DataFrame(boots); bt.to_csv(out / "E7_saga_bootstrap.csv", index=False)
    pd.DataFrame(fitted).to_csv(out / "E7_saga_fitted.csv", index=False)
    # win/tie/loss summary of SAGA vs each rule over (model, cost) settings
    wtl = bt.groupby("comparison").agg(settings=("cost_diff", "size"), saga_significantly_better=("saga_better", "sum"),
                                       saga_significantly_worse=("saga_worse", "sum"),
                                       mean_cost_diff=("cost_diff", "mean")).reset_index()
    wtl["no_significant_difference"] = wtl.settings - wtl.saga_significantly_better - wtl.saga_significantly_worse
    wtl.to_csv(out / "E7_saga_win_tie_loss.csv", index=False)
    log(f"win/tie/loss:\n{wtl.to_string()}")
    # figure: cost vs c_FN per c_abs (first model)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m0 = a.models[0]
    show = ["SAGA", "label Mondrian conformal (alpha 0.1)", "marginal conformal (alpha 0.1)",
            "label-shift weighted conformal (P&R 2021)", "cost-optimal threshold, no abstention", "F1-tuned threshold, no abstention"]
    cols = ["#6a4ce2", "#257de0", "#f47230", "#999999", "#00b894", "#191919"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=False)
    for ax, c_abs in zip(axes, (0.25, 0.5, 1.0)):
        for rname, col in zip(show, cols):
            t = res[(res.model == m0) & (res.c_abs == c_abs) & (res.rule == rname)].sort_values("c_fn")
            ax.plot(t.c_fn, t.march_cost, marker="o", lw=2.4 if rname == "SAGA" else 1.4, color=col, label=rname)
        ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["2", "5", "10", "20"])
        ax.set_xlabel("cost of a missed churner (c_FN; c_FP = 1)"); ax.set_title(f"abstention cost c_abs = {c_abs}", loc="left", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("March cost per customer")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle(f"Expected March cost, {m0} base model (lower is better)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "E7_saga_cost_curves.png", dpi=150); plt.close(fig)
    (out / "E7_saga_notes.json").write_text(json.dumps(dict(
        costs=COSTS, c_fp=C_FP, models=a.models, seeds=a.seeds, bootstrap_reps=a.bootstrap_reps,
        note="paired bootstrap over March customers; within-March sampling uncertainty only"), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
