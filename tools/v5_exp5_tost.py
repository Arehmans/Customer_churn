"""Exp 5: equivalence (TOST) of CAC (cost-aware conformal abstention, ex-SAGA) vs Chow's reject rule on March.

Decisions are recomputed exactly as in run_paper_exps.py (E8a) from the cached seed-averaged predictions of
runs/study_full (read-only): Platt on Feb calib, CAC = SAGA(no groups, no prior shift, cost-aware levels, threshold
fallback) fitted on Feb calib/conformal/selection subsets, Chow = Bayes reject rule on Platt probabilities.
Per-customer paired cost difference CAC - Chow; TOST at alpha=0.05 with margins 0.005 (pre-stated), 0.0025, 0.01.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V  # noqa: E402
from run_paper_exps import chow, cost_vec, load_meta, saga_fit  # noqa: E402

OUT = V.OUT / "5_tost_cac_vs_chow"
MARGINS = [0.005, 0.0025, 0.01]
B = 2000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = V.Logger(OUT / "log.txt")
    y_feb, y_mar, returning, g_feb, g_mar, idx = load_meta(V.STUDY, "configs/full.yaml", "study_full")  # read-only
    n = len(y_mar)
    calib, th, cf = idx["calib"], idx["thresh"], idx["conformal"]
    rng = np.random.default_rng(4242)
    draws = [rng.integers(0, n, n) for _ in range(B)]
    log(f"March n={n}; bootstrap B={B} seed 4242; margins {MARGINS}")
    e8a = pd.read_csv(V.STUDY / "E8a_strong_baselines.csv")
    rows = []
    for m in ["xgboost", "catboost", "lightgbm"]:
        zs = [np.load(V.STUDY / "cache" / f"{m}_seed{s}.npz") for s in V.SEEDS]
        pf_raw, pm_raw = np.mean([z["pf"] for z in zs], 0), np.mean([z["pm"] for z in zs], 0)
        sc = V.platt_fit(pf_raw[calib], y_feb[calib])
        pm = sc.platt(pm_raw)
        for c_fn, c_abs in V.COSTS:
            sg = saga_fit(pf_raw, y_feb, g_feb, calib, cf, th, pm_raw, g_mar, c_fn, c_abs)
            r = sg.predict(pm_raw, g_mar)
            c_cac = cost_vec(y_mar, r["decided"], r["yhat"].astype(bool), c_fn, c_abs)
            d_ch, y_ch = chow(pm, c_fn, c_abs)
            c_chow = cost_vec(y_mar, d_ch, y_ch.astype(bool), c_fn, c_abs)
            diff = c_cac - c_chow
            md = diff.mean()
            bd = np.array([diff[ix].mean() for ix in draws])
            lo90, hi90 = np.percentile(bd, [5, 95])
            se = diff.std(ddof=1) / np.sqrt(n)
            ref = e8a[(e8a.model == m) & (e8a.c_fn == c_fn) & (e8a.c_abs == c_abs) & (e8a.rule.str.startswith("Chow"))]
            row = dict(model=m, c_fn=c_fn, c_fp=1.0, c_abs=c_abs, cac_rule=sg.rule_, cac_cost=c_cac.mean(),
                       chow_cost=c_chow.mean(), mean_diff=md, ci90_low=lo90, ci90_high=hi90, se=se,
                       share_customers_with_different_decision=float(np.mean(diff != 0)),
                       e8a_saga_minus_chow=float(ref.saga_minus_rule.iloc[0]) if len(ref) else np.nan)
            for mg in MARGINS:
                p_lo_b = float(np.mean(bd <= -mg))       # H0: diff <= -margin
                p_hi_b = float(np.mean(bd >= mg))        # H0: diff >= +margin
                t1, t2 = (md + mg) / se, (md - mg) / se
                p_t = max(stats.t.sf(t1, n - 1), stats.t.cdf(t2, n - 1))
                tag = f"m{mg:g}"
                row.update({f"tost_p_boot_{tag}": max(p_lo_b, p_hi_b),
                            f"equiv_ci90_{tag}": bool(lo90 > -mg and hi90 < mg),
                            f"tost_p_t_{tag}": float(p_t), f"equiv_t_{tag}": bool(p_t < 0.05)})
            rows.append(row)
            log(f"{m} c_fn={c_fn} c_abs={c_abs}: CAC {c_cac.mean():.5f} Chow {c_chow.mean():.5f} diff {md:+.5f} "
                f"90%CI [{lo90:+.5f},{hi90:+.5f}] eq@0.005={row['equiv_ci90_m0.005']}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tost_per_setting.csv", index=False)
    summ = []
    for mg in MARGINS:
        tag = f"m{mg:g}"
        summ.append(dict(margin=mg, settings=len(df), equivalent_bootstrap_ci90=int(df[f"equiv_ci90_{tag}"].sum()),
                         equivalent_t_test=int(df[f"equiv_t_{tag}"].sum()),
                         max_abs_ci90_bound=float(np.maximum(df.ci90_low.abs(), df.ci90_high.abs()).max())))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "tost_summary.csv", index=False)
    chk = (df.mean_diff - df.e8a_saga_minus_chow).abs().max()
    log(f"max |recomputed diff - E8a saga_minus_rule| = {chk:.2e}")
    log(f"summary:\n{s.to_string()}")


if __name__ == "__main__":
    main()
