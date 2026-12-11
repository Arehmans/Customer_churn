"""Exp 6: restricted freshness test.

Snapshots at 2017-01-31 (stale) and 2017-02-28 (fresh) were rebuilt with kkchurn.features.build_snapshot into
work/features/v5_extra (see tools/v5_common.prepare_v5) and compared with the study_full snapshots.
The frozen seed models of runs/study_full scored the March cohort with both snapshots; those scores are stored in
runs/study_full/cache/<learner>_seed<s>.npz (pm = fresh, ps = stale). For LightGBM the saved boosters are re-loaded
and re-scored on the rebuilt matrices to verify the cached scores; logistic regression (deterministic) is refitted
with the frozen C to verify its cache. Seed-averaged scores are used (as in E3; LR has one seed).
Delta AP = AP(stale) - AP(fresh), 200 paired bootstrap resamples (seed 4242) within each analysed set.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V  # noqa: E402

OUT = V.OUT / "6_restricted_freshness"
LEARNERS = ["logreg", "lightgbm", "xgboost", "catboost", "ft_transformer"]


def fast_ap_prep(y, s):
    o = np.argsort(-s, kind="mergesort")
    ss = s[o]
    last = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    return o, last


def fast_ap(y, w, o, last):
    """Weighted average precision identical to sklearn's step-wise definition."""
    yo, wo = y[o], w[o]
    tp = np.cumsum(wo * yo)[last]
    fp = np.cumsum(wo * (1 - yo))[last]
    tot = tp[-1]
    if tot <= 0:
        return np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    rec = tp / tot
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = V.Logger(OUT / "log.txt")
    from sklearn.metrics import average_precision_score
    d = V.load_data()
    y = d["y_mar"].astype(np.int64)
    n = len(y)
    # ---- snapshot rebuild check
    root = V.ROOT / "work" / "features"
    for cut in ("2017-01-31", "2017-02-28"):
        a = pl.read_parquet(root / "v5_extra" / f"features_cutoff_{cut}.parquet")
        b = pl.read_parquet(root / "study_full" / f"features_cutoff_{cut}.parquet")
        log(f"snapshot {cut}: rebuilt {a.shape}, study_full {b.shape}, identical={a.equals(b)}")
    # ---- scores
    S = {}
    for m in LEARNERS:
        seeds = [11] if m == "logreg" else V.SEEDS
        zs = [np.load(V.STUDY / "cache" / f"{m}_seed{s}.npz") for s in seeds]
        S[m] = (np.mean([z["pm"] for z in zs], 0), np.mean([z["ps"] for z in zs], 0))
    # verify LightGBM caches with the saved boosters, LR by refit
    import lightgbm as lgb
    for s in V.SEEDS:
        b = lgb.Booster(model_file=str(V.STUDY / "cache" / f"lightgbm_seed{s}.txt"))
        z = np.load(V.STUDY / "cache" / f"lightgbm_seed{s}.npz")
        dm, ds = np.abs(b.predict(d["Xm"]) - z["pm"]).max(), np.abs(b.predict(d["Xs"]) - z["ps"]).max()
        log(f"LightGBM seed {s}: saved booster re-scored on rebuilt snapshots, max |diff| fresh {dm:.2e} stale {ds:.2e}")
    from kkchurn import modeling as MD
    feats, cat = list(d["feats"]), list(d["cat"])
    idx = V.idx_of(d)
    lr = MD.make_logreg(feats, cat, V.tuned_params()["logreg"]["C"]).fit(d["Xf"][d["dev_tr"]], d["y_feb"][d["dev_tr"]])
    z = np.load(V.STUDY / "cache" / "logreg_seed11.npz")
    log(f"LR refit (frozen C) on dev_tr: max |diff| vs cache fresh {np.abs(lr.predict_proba(d['Xm'])[:, 1] - z['pm']).max():.2e} "
        f"stale {np.abs(lr.predict_proba(d['Xs'])[:, 1] - z['ps']).max():.2e}")
    # ---- unrestricted check vs E3
    xg_f, xg_s = S["xgboost"]
    dfull = average_precision_score(y, xg_s) - average_precision_score(y, xg_f)
    log(f"unrestricted XGBoost delta AP (stale - fresh) = {dfull:+.4f}; target -0.093 within 0.002: {abs(dfull + 0.093) <= 0.002}")
    # ---- sets
    ret = d["returning"].astype(bool)
    new_ten = d["g_mar"].astype(bool)      # tenure group at the March cutoff: first txn < 60 days or none
    restr = {"unrestricted": np.ones(n, bool),
             "history at both cutoffs (>=1 txn on/before 2017-01-31)": d["mar_hist_at_feb"] & d["mar_hist_at_mar"],
             "strict: >=1 txn in the 90 days before 2017-01-31": (d["mar_ntxn90_at_feb"] >= 1) & d["mar_hist_at_mar"]}
    subs = {"all": np.ones(n, bool), "returning_ids": ret, "unseen_ids": ~ret,
            "established (tenure >= 60d at Mar cutoff)": ~new_ten, "new (tenure < 60d or none)": new_ten}
    rows = []
    for rname, rm in restr.items():
        for sname, sm in subs.items():
            mask = rm & sm
            ix = np.flatnonzero(mask)
            ys = y[ix]
            if len(ix) == 0 or ys.min() == ys.max():
                rows.append(dict(restriction=rname, subgroup=sname, n=len(ix), note="too few / single class"))
                continue
            rng = np.random.default_rng(4242)
            W = [np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix)).astype(float) for _ in range(200)]
            for m in LEARNERS:
                pf_, ps_ = S[m][0][ix], S[m][1][ix]
                of, lf = fast_ap_prep(ys, pf_)
                os_, ls_ = fast_ap_prep(ys, ps_)
                ap_f, ap_s = average_precision_score(ys, pf_), average_precision_score(ys, ps_)
                bd = np.array([fast_ap(ys, w, os_, ls_) - fast_ap(ys, w, of, lf) for w in W])
                rows.append(dict(restriction=rname, subgroup=sname, learner=m, n=len(ix), churners=int(ys.sum()),
                                 churn_rate=float(ys.mean()), ap_fresh=ap_f, ap_stale=ap_s, delta_ap=ap_s - ap_f,
                                 ci95_low=float(np.percentile(bd, 2.5)), ci95_high=float(np.percentile(bd, 97.5)),
                                 boot_reps=200))
            r = [q for q in rows if q.get("learner") == "xgboost"][-1]
            log(f"{rname} | {sname}: n={len(ix):,} churn {ys.mean():.4f} XGB dAP {r['delta_ap']:+.4f} "
                f"[{r['ci95_low']:+.4f},{r['ci95_high']:+.4f}]")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "restricted_freshness.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
