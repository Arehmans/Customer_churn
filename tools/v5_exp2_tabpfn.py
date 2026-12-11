"""Exp 2: TabPFN baseline at its training-size limit, plus LightGBM on the same subsamples (fair equal-data comparison).

For seed s in 11..55: stratified 10,000-row subsample of the Feb dev subset (rng seed s). TabPFN (default classifier of
tabpfn 10.3.0, GPU) and LightGBM with the selected E2 params (9,000 train / 1,000 early-stopping rows, stratified) are
fitted on the same rows. Because TabPFN inference ran at ~100 rows/s on the shared GPU, TabPFN is scored on fixed
random evaluation samples (seed 4242): 100,000 March subscribers, 20,000 Feb calib rows (stratified, for Platt) and
20,000 Feb conformal-subset rows (stratified, Feb holdout). All models (TabPFN, LightGBM-10k, study XGBoost) are
compared on exactly these rows; LightGBM-10k is also reported on the full March cohort.
Paired AP difference vs the seed-averaged XGBoost of runs/study_full (cache; trained on the full dev subset) with 200
paired bootstrap resamples of the March sample (seed 4242).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V  # noqa: E402
from kkchurn import metrics as M  # noqa: E402

OUT = V.OUT / "2_tabpfn"
N_MAR, N_CAL = 100_000, 20_000


def strat_sub(ix, y, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for c in (0, 1):
        m = ix[y[ix] == c]
        out.append(rng.choice(m, int(round(n * len(m) / len(ix))), replace=False))
    return np.sort(np.concatenate(out))


def predict_chunks(model, X, bs=20000, log=None, tag=""):
    out, t0 = [], time.time()
    for i in range(0, len(X), bs):
        out.append(model.predict_proba(X[i:i + bs])[:, 1])
        if log:
            log(f"    {tag}: {min(i + bs, len(X)):,}/{len(X):,} rows ({time.time() - t0:.0f}s)")
    return np.concatenate(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = V.Logger(OUT / "log.txt")
    import tabpfn
    import torch
    from tabpfn import TabPFNClassifier
    from kkchurn.study import fit_lgb
    log(f"tabpfn {tabpfn.__version__}, torch {torch.__version__}, hardware {json.dumps(V.hardware())}")
    d = V.load_data()
    feats, cat = list(d["feats"]), list(d["cat"])
    Xf, Xm, y, ym, ret = d["Xf"], d["Xm"], d["y_feb"], d["y_mar"], d["returning"].astype(bool)
    idx = V.idx_of(d)
    dev = idx["dev"]
    rng = np.random.default_rng(4242)
    mix = np.sort(rng.choice(len(ym), N_MAR, replace=False))
    cal_s, cf_s = strat_sub(idx["calib"], y, N_CAL, 4242), strat_sub(idx["conformal"], y, N_CAL, 4243)
    ys, rs = ym[mix], ret[mix]
    log(f"evaluation samples: March {len(mix):,} (churn {ys.mean():.4f}, returning {rs.mean():.4f}); "
        f"calib {len(cal_s):,}; conformal {len(cf_s):,}")
    np.savez(OUT / "evaluation_sample_indices.npz", march=mix, calib=cal_s, conformal=cf_s)
    cat_ix = [feats.index(c) for c in cat]
    prm = V.tuned_params()["lightgbm"]
    rows, P = [], {"tabpfn": [], "lightgbm_10k": []}
    lgb_full = []
    for s in V.SEEDS:
        sub = strat_sub(dev, y, 10000, s)
        log(f"seed {s}: training subsample n={len(sub)}, churn {y[sub].mean():.4f}")
        cache = OUT / f"tabpfn_preds_seed{s}.npz"
        if cache.exists():
            z = np.load(cache)
            pc, pcf, pm, tfit, tpred, mp = z["pc"], z["pcf"], z["pm"], float(z["tfit"]), float(z["tpred"]), str(z["model"])
            log(f"  reusing cached TabPFN predictions {cache.name}")
        else:
            t0 = time.time()
            clf = TabPFNClassifier(device="cuda", random_state=s, categorical_features_indices=cat_ix)
            clf.fit(Xf[sub], y[sub])
            tfit = time.time() - t0
            mp = str(getattr(clf, "model_path", "?"))
            log(f"  TabPFN fit {tfit:.1f}s (model_path={mp}, n_estimators={getattr(clf, 'n_estimators', '?')})")
            t0 = time.time()
            pc = predict_chunks(clf, Xf[cal_s], log=log, tag="calib")
            pcf = predict_chunks(clf, Xf[cf_s], log=log, tag="conformal")
            pm = predict_chunks(clf, Xm[mix], log=log, tag="March")
            tpred = time.time() - t0
            np.savez(cache, pc=pc, pcf=pcf, pm=pm, tfit=tfit, tpred=tpred, model=mp)
            del clf
            torch.cuda.empty_cache()
        # LightGBM on the same rows
        r_ = np.random.default_rng(s)
        va = np.zeros(len(sub), bool)
        for c in (0, 1):
            m = np.flatnonzero(y[sub] == c)
            va[r_.choice(m, int(round(0.1 * len(m))), replace=False)] = True
        lg = fit_lgb(Xf[sub[~va]], y[sub[~va]], Xf[sub[va]], y[sub[va]], feats, cat, prm, s)
        lm_full = lg.predict(Xm)
        lgb_full.append(lm_full)
        preds = {"tabpfn": (pc, pcf, pm), "lightgbm_10k": (lg.predict(Xf[cal_s]), lg.predict(Xf[cf_s]), lm_full[mix])}
        for name, (rc, rcf, rm) in preds.items():
            sc = V.platt_fit(rc, y[cal_s])
            cm = sc.platt(rm)
            P[name].append(rm)
            for g, msk in [("all", np.ones(len(ys), bool)), ("returning_ids", rs), ("unseen_ids", ~rs)]:
                rows.append(dict(model=name, seed=s, eval="March sample 100k (Platt)", subgroup=g, **M.prob_metrics(ys[msk], cm[msk], 15)))
            rows.append(dict(model=name, seed=s, eval="Feb holdout conformal sample 20k (Platt)", subgroup="all",
                             **M.prob_metrics(y[cf_s], sc.platt(rcf), 15)))
        sc = V.platt_fit(lg.predict(Xf[idx["calib"]]), y[idx["calib"]])
        for g, msk in [("all", np.ones(len(ym), bool)), ("returning_ids", ret), ("unseen_ids", ~ret)]:
            rows.append(dict(model="lightgbm_10k", seed=s, eval="March full cohort (Platt on full calib)", subgroup=g,
                             **M.prob_metrics(ym[msk], sc.platt(lm_full[msk]), 15)))
        rows.append(dict(model="tabpfn", seed=s, eval="timing", fit_seconds=tfit, predict_seconds=tpred,
                         n_predicted=len(cal_s) + len(cf_s) + len(mix), rows_per_second=(len(cal_s) + len(cf_s) + len(mix)) / tpred,
                         model_path=mp))
        log(f"  March-sample AP: TabPFN {average_precision_score(ys, pm):.4f}, LightGBM-10k {average_precision_score(ys, lm_full[mix]):.4f} "
            f"(best_iter {lg.best_iter}); TabPFN fit {tfit:.0f}s predict {tpred:.0f}s")
        pd.DataFrame(rows).to_csv(OUT / "tabpfn_runs.csv", index=False)
    df = pd.DataFrame(rows)
    met = ["average_precision", "roc_auc", "log_loss", "brier"]
    summ = df[df["eval"] != "timing"].groupby(["model", "eval", "subgroup"])[met].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(OUT / "tabpfn_summary.csv", index=False)
    zs = [np.load(V.STUDY / "cache" / f"xgboost_seed{s}.npz") for s in V.SEEDS]
    xg = np.mean([z["pm"] for z in zs], 0)[mix]
    rb = np.random.default_rng(4242)
    draws = [rb.integers(0, len(ys), len(ys)) for _ in range(200)]
    cmp = []
    for name in P:
        e = np.mean(P[name], 0)
        bd = [average_precision_score(ys[ix], e[ix]) - average_precision_score(ys[ix], xg[ix]) for ix in draws]
        cmp.append(dict(model=f"{name} (seed-averaged over 5 subsamples of 10k)", eval="March sample 100k",
                        ap=average_precision_score(ys, e), ap_xgboost_full_dev_seedavg=average_precision_score(ys, xg),
                        ap_diff=average_precision_score(ys, e) - average_precision_score(ys, xg),
                        ci95_low=float(np.percentile(bd, 2.5)), ci95_high=float(np.percentile(bd, 97.5)), reps=200))
    e = np.mean(P["tabpfn"], 0); l_ = np.mean(P["lightgbm_10k"], 0)
    bd = [average_precision_score(ys[ix], e[ix]) - average_precision_score(ys[ix], l_[ix]) for ix in draws]
    cmp.append(dict(model="tabpfn minus lightgbm_10k (both seed-averaged, same training rows)", eval="March sample 100k",
                    ap_diff=average_precision_score(ys, e) - average_precision_score(ys, l_),
                    ci95_low=float(np.percentile(bd, 2.5)), ci95_high=float(np.percentile(bd, 97.5)), reps=200))
    pd.DataFrame(cmp).to_csv(OUT / "tabpfn_vs_xgboost.csv", index=False)
    log(f"summary:\n{summ.to_string()}\ncomparisons:\n{pd.DataFrame(cmp).to_string()}")


if __name__ == "__main__":
    main()
