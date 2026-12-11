"""E8: robustness experiments for the paper, from the cached seed-averaged predictions of run_study.py.

E8a  stronger decision baselines at every cost setting:
       - Chow's cost-based reject rule on Platt-calibrated probabilities (Bayes-optimal if calibrated)
       - cost-tuned two-threshold rule (abstain band chosen directly on the February threshold subset, no conformal)
     and per-class March coverage of SAGA's chosen levels (alpha_0, alpha_1).
E8b  decision-rate-matched comparison: confidence abstention and label Mondrian with one common alpha, each set on
     February so that its February decision rate equals SAGA's; compare March cost and selective risk.
E8c  calibration-set size: conformal and threshold subsets subsampled to 5..100%, 20 repeats.
E8d  10 re-splits of the February held-out rows (calib / thresh / conformal; dev and models unchanged).
All selection uses February only; March labels only for evaluation.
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
from kkchurn.logutil import log, set_log_file  # noqa: E402

COSTS = [(c_fn, c_abs) for c_fn in (2.0, 5.0, 10.0, 20.0) for c_abs in (0.25, 0.5, 1.0)]
C_FP = 1.0
TGRID = np.linspace(0.005, 0.995, 199)


def cost_vec(y, dec, yhat, c_fn, c_abs, c_fp=C_FP):
    return (c_fn * (dec & ~yhat & (y == 1)) + c_fp * (dec & yhat & (y == 0)) + c_abs * (~dec)).astype(float)


def load_meta(out: Path, cfg_path: str, run_name: str):
    meta = out / "cache" / "meta.npz"
    if not meta.exists():
        from kkchurn.config import load_config
        from kkchurn.study import prepare
        import polars as pl
        ctx = prepare(load_config(cfg_path, {"run_name": run_name}))
        np.savez(meta, y_feb=ctx.y_feb, y_mar=ctx.y_mar, returning=ctx.returning,
                 g_feb=SG.group_of(ctx.feb["days_since_first_txn"].cast(pl.Float64).to_numpy()),
                 g_mar=SG.group_of(ctx.mar["days_since_first_txn"].cast(pl.Float64).to_numpy()),
                 **{f"idx_{k}": v for k, v in ctx.idx.items()})
    z = np.load(meta)
    idx = {k[4:]: z[k] for k in z.files if k.startswith("idx_")}
    return z["y_feb"], z["y_mar"], z["returning"], z["g_feb"], z["g_mar"], idx


def chow(p, c_fn, c_abs, c_fp=C_FP):
    """Bayes decision with reject option for calibrated p = P(churn)."""
    r_pos, r_neg = c_fp * (1 - p), c_fn * p
    dec = np.minimum(r_pos, r_neg) > c_abs
    return ~dec, (r_pos <= r_neg)


def two_threshold_fit(p, y, c_fn, c_abs):
    """Choose lo <= hi on February: predict 0 if p < lo, 1 if p >= hi, abstain in between."""
    o = np.argsort(p)
    ps, ys = p[o], y[o]
    cum1 = np.r_[0, np.cumsum(ys == 1)]          # churners among the k lowest scores
    cum0 = np.r_[0, np.cumsum(ys == 0)]
    k = np.searchsorted(ps, TGRID, side="left")  # number of rows with p < t
    n = len(p)
    best = (np.inf, 0.5, 0.5)
    for i, lo in enumerate(TGRID):
        kl = k[i]
        kh = k[i:]                                 # hi >= lo
        fn = cum1[kl]
        fp = cum0[n] - cum0[kh]
        ab = kh - kl
        c = (c_fn * fn + C_FP * fp + c_abs * ab) / n
        j = int(np.argmin(c))
        if c[j] < best[0]:
            best = (float(c[j]), float(lo), float(TGRID[i + j]))
    return best


def two_threshold_apply(p, lo, hi):
    return (p < lo) | (p >= hi), p >= hi


def saga_fit(pf_raw, y_feb, g, calib, conf, sel, pm_raw, g_mar, c_fn, c_abs, fallback=True):
    return SG.SAGA(False, False, True, c_fn, C_FP, c_abs, threshold_candidates=fallback).fit(
        pf_raw, y_feb, g, calib, conf, sel, pm_raw, g_mar)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--run-name", default="study_full")
    ap.add_argument("--models", nargs="+", default=["xgboost", "catboost", "lightgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args(argv)
    out = Path(__file__).resolve().parent / "runs" / a.run_name
    y_feb, y_mar, returning, g_feb, g_mar, idx = load_meta(out, a.config, a.run_name)
    set_log_file(out / "paper_exps_log.txt")
    n = len(y_mar)
    rng = np.random.default_rng(4242)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float32) for _ in range(a.reps)])

    def boot(diff):
        bd = (W @ diff) / n
        return float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))

    preds = {}
    for m in a.models:
        zs = [np.load(out / "cache" / f"{m}_seed{s}.npz") for s in a.seeds]
        preds[m] = (np.mean([z["pf"] for z in zs], 0), np.mean([z["pm"] for z in zs], 0))
    calib, th, cf = idx["calib"], idx["thresh"], idx["conformal"]

    # ------------------------------------------------------------------ E8a + E8b
    rows_a, rows_b = [], []
    for m in a.models:
        pf_raw, pm_raw = preds[m]
        sc = MD.Scorer(None, {}, None, None); sc.fit_platt(pf_raw[calib], y_feb[calib])
        pf, pm = sc.platt(pf_raw), sc.platt(pm_raw)
        for c_fn, c_abs in COSTS:
            sg = saga_fit(pf_raw, y_feb, g_feb, calib, cf, th, pm_raw, g_mar, c_fn, c_abs)
            r = sg.predict(pm_raw, g_mar)
            sd, sy = r["decided"], r["yhat"].astype(bool)
            c_saga = cost_vec(y_mar, sd, sy, c_fn, c_abs)
            rules = {}
            rules["Chow reject rule (calibrated p)"] = chow(pm, c_fn, c_abs)
            _, lo, hi = two_threshold_fit(pf[th], y_feb[th], c_fn, c_abs)
            rules[f"cost-tuned two-threshold rule"] = two_threshold_apply(pm, lo, hi)
            for name, (d, yh) in rules.items():
                cv = cost_vec(y_mar, d, yh.astype(bool), c_fn, c_abs)
                lo95, hi95 = boot(c_saga - cv)
                met = M.abstention_metrics(y_mar, d, yh.astype(int))
                rows_a.append(dict(model=m, c_fn=c_fn, c_abs=c_abs, rule=name, march_cost=cv.mean(), saga_cost=c_saga.mean(),
                                   saga_minus_rule=c_saga.mean() - cv.mean(), ci95_low=lo95, ci95_high=hi95,
                                   decided=met["singleton_decision_coverage"], selective_risk=met["selective_risk"],
                                   churn_recall_all=met["churn_recall_all_churners"]))
            cov0 = float(r["inc0"][y_mar == 0].mean()); cov1 = float(r["inc1"][y_mar == 1].mean())
            met_s = M.abstention_metrics(y_mar, sd, sy.astype(int))
            rows_a.append(dict(model=m, c_fn=c_fn, c_abs=c_abs, rule="SAGA", march_cost=c_saga.mean(), saga_cost=c_saga.mean(),
                               decided=met_s["singleton_decision_coverage"], selective_risk=met_s["selective_risk"],
                               churn_recall_all=met_s["churn_recall_all_churners"], saga_rule=sg.rule_,
                               alpha0=sg.alphas_[0], alpha1=sg.alphas_[1],
                               march_cov_class0=cov0 if sg.rule_ == "conformal" else np.nan,
                               march_cov_class1=cov1 if sg.rule_ == "conformal" else np.nan))
            # E8b: decision-rate matched on February (threshold subset)
            if sg.rule_ == "conformal":
                rf = sg.predict(pf_raw[th], g_feb[th])["decided"].mean()
                tau = MD.matched_confidence_tau(pf[th], rf)
                d1, y1 = MD.abstain_confidence(pm, tau)
                # label Mondrian with one common alpha matched to the same February decision rate
                best_a, best_gap = None, np.inf
                for al in np.linspace(0.005, 0.6, 120):
                    c = MD.fit_conformal(pf[cf], y_feb[cf], al)
                    gap = abs(MD.abstain_conformal(pf[th], c, "mondrian")[0].mean() - rf)
                    if gap < best_gap:
                        best_a, best_gap = al, gap
                c = MD.fit_conformal(pf[cf], y_feb[cf], best_a)
                d2, y2, _, _ = MD.abstain_conformal(pm, c, "mondrian")
                for name, (d, yh) in {"SAGA": (sd, sy), "confidence abstention (Feb rate-matched)": (d1, y1),
                                      f"label Mondrian, common alpha (Feb rate-matched)": (d2, y2)}.items():
                    cv = cost_vec(y_mar, d, yh.astype(bool), c_fn, c_abs)
                    met = M.abstention_metrics(y_mar, d, yh.astype(int))
                    lo95, hi95 = boot(c_saga - cv) if name != "SAGA" else (np.nan, np.nan)
                    rows_b.append(dict(model=m, c_fn=c_fn, c_abs=c_abs, rule=name, feb_decision_rate_target=rf,
                                       march_decided=met["singleton_decision_coverage"], march_cost=cv.mean(),
                                       selective_risk=met["selective_risk"], churn_recall_all=met["churn_recall_all_churners"],
                                       decided_precision=met["decided_precision"], saga_minus_rule=c_saga.mean() - cv.mean(),
                                       ci95_low=lo95, ci95_high=hi95))
        log(f"E8a/b done for {m}")
    ea, eb = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    ea.to_csv(out / "E8a_strong_baselines.csv", index=False)
    eb.to_csv(out / "E8b_rate_matched.csv", index=False)
    for df, nm in [(ea, "E8a"), (eb, "E8b")]:
        d = df[df.rule != "SAGA"].copy()
        d["saga_better"] = d.ci95_high < 0
        d["saga_worse"] = d.ci95_low > 0
        s = d.groupby("rule").agg(settings=("saga_better", "size"), saga_better=("saga_better", "sum"),
                                  saga_worse=("saga_worse", "sum"), mean_diff=("saga_minus_rule", "mean")).reset_index()
        s.to_csv(out / f"{nm}_win_tie_loss.csv", index=False)
        log(f"{nm}:\n{s.to_string()}")

    # ------------------------------------------------------------------ E8c calibration-set size (xgboost)
    m0 = a.models[0]
    pf_raw, pm_raw = preds[m0]
    sc = MD.Scorer(None, {}, None, None); sc.fit_platt(pf_raw[calib], y_feb[calib])
    pf, pm = sc.platt(pf_raw), sc.platt(pm_raw)
    rows_c = []
    rr = np.random.default_rng(7)
    for c_fn, c_abs in [(5.0, 0.5), (10.0, 0.5), (20.0, 0.5)]:
        for frac in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            for rep in range(20 if frac < 1 else 1):
                cf_s = np.sort(rr.choice(cf, max(50, int(frac * len(cf))), replace=False)) if frac < 1 else cf
                th_s = np.sort(rr.choice(th, max(50, int(frac * len(th))), replace=False)) if frac < 1 else th
                sg = saga_fit(pf_raw, y_feb, g_feb, calib, cf_s, th_s, pm_raw, g_mar, c_fn, c_abs)
                r = sg.predict(pm_raw, g_mar)
                _, lo, hi = two_threshold_fit(pf[th_s], y_feb[th_s], c_fn, c_abs)
                d2, y2 = two_threshold_apply(pm, lo, hi)
                rows_c.append(dict(c_fn=c_fn, c_abs=c_abs, fraction=frac, n_conformal=len(cf_s), n_selection=len(th_s), rep=rep,
                                   saga_cost=cost_vec(y_mar, r["decided"], r["yhat"].astype(bool), c_fn, c_abs).mean(),
                                   two_threshold_cost=cost_vec(y_mar, d2, y2, c_fn, c_abs).mean(),
                                   saga_decided=r["decided"].mean(), saga_rule=sg.rule_))
    ec = pd.DataFrame(rows_c); ec.to_csv(out / "E8c_calibration_size_runs.csv", index=False)
    ecs = ec.groupby(["c_fn", "c_abs", "fraction"]).agg(n_conformal=("n_conformal", "first"), saga_mean=("saga_cost", "mean"),
                                                         saga_sd=("saga_cost", "std"), two_thr_mean=("two_threshold_cost", "mean"),
                                                         two_thr_sd=("two_threshold_cost", "std")).reset_index()
    ecs.to_csv(out / "E8c_calibration_size_summary.csv", index=False)
    log(f"E8c:\n{ecs.to_string()}")

    # ------------------------------------------------------------------ E8d 10 re-splits of the held-out February rows
    held = np.concatenate([calib, th, cf])
    sizes = [len(calib), len(th), len(cf)]
    rows_d = []
    for sp in range(10):
        r_ = np.random.default_rng(1000 + sp)
        new = []
        for cls in (0, 1):
            h = held[y_feb[held] == cls].copy(); r_.shuffle(h)
            fr = np.cumsum(sizes) / sum(sizes)
            b = np.round(fr * len(h)).astype(int)
            new.append((h[:b[0]], h[b[0]:b[1]], h[b[1]:]))
        ca, tt, cc = (np.sort(np.concatenate([new[0][i], new[1][i]])) for i in range(3))
        sc = MD.Scorer(None, {}, None, None); sc.fit_platt(pf_raw[ca], y_feb[ca])
        pf, pm = sc.platt(pf_raw), sc.platt(pm_raw)
        cal = MD.fit_conformal(pf[cc], y_feb[cc], 0.1)
        for c_fn, c_abs in [(5.0, 0.5), (10.0, 0.5), (20.0, 0.5), (10.0, 1.0)]:
            sg = saga_fit(pf_raw, y_feb, g_feb, ca, cc, tt, pm_raw, g_mar, c_fn, c_abs)
            r = sg.predict(pm_raw, g_mar)
            res = {"SAGA": (r["decided"], r["yhat"].astype(bool))}
            res["Chow reject rule"] = chow(pm, c_fn, c_abs)
            _, lo, hi = two_threshold_fit(pf[tt], y_feb[tt], c_fn, c_abs)
            res["cost-tuned two-threshold rule"] = two_threshold_apply(pm, lo, hi)
            d, yh, _, _ = MD.abstain_conformal(pm, cal, "mondrian"); res["label Mondrian (alpha 0.1)"] = (d, yh)
            ts = TGRID
            est = [cost_vec(y_feb[tt], np.ones(len(tt), bool), pf[tt] >= t, c_fn, c_abs).mean() for t in ts]
            t_c = ts[int(np.argmin(est))]
            res["cost-optimal threshold"] = (np.ones(n, bool), pm >= t_c)
            for name, (d, yh) in res.items():
                rows_d.append(dict(split=sp, c_fn=c_fn, c_abs=c_abs, rule=name,
                                   march_cost=cost_vec(y_mar, d, yh.astype(bool), c_fn, c_abs).mean()))
        log(f"E8d split {sp} done")
    ed = pd.DataFrame(rows_d); ed.to_csv(out / "E8d_resplits_runs.csv", index=False)
    piv = ed.pivot_table(index=["split", "c_fn", "c_abs"], columns="rule", values="march_cost")
    eds = ed.groupby(["c_fn", "c_abs", "rule"]).march_cost.agg(["mean", "std"]).reset_index()
    wins = []
    for (c_fn, c_abs), g in piv.groupby(level=[1, 2]):
        for col in g.columns:
            if col != "SAGA":
                wins.append(dict(c_fn=c_fn, c_abs=c_abs, rule=col, saga_lower_in_splits=int((g["SAGA"] < g[col]).sum()), splits=len(g)))
    eds.to_csv(out / "E8d_resplits_summary.csv", index=False)
    pd.DataFrame(wins).to_csv(out / "E8d_resplits_wins.csv", index=False)
    log(f"E8d:\n{eds.to_string()}\n{pd.DataFrame(wins).to_string()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
