"""E9: second dataset (Cell2Cell telecom churn, Duke / Teradata Center, Kaggle jpacse/datasets-for-churn-telecom).

Only cell2celltrain.csv has labels (51,047 customers); cell2cellholdout.csv has none and is not used. The data has no
time stamp, so two evaluation designs are used:
  iid    : stratified random 70/30 split (source / target)
  shift  : source = customers with MonthsInService above the 25th percentile, target = the newest 25%
           (a cohort-mix shift, the closest analogue to KKBox's returning-vs-new change; NOT a temporal split)
Within the source: the same 60/15/10/15 dev / calib / selection / conformal protocol as KKBox.
Models: logistic regression, LightGBM, XGBoost (12 random-search trials each, 5 seeds; LR 6 trials, 1 seed).
Then: probability metrics, EM label-shift estimate, conformal coverage by class, and the cost-based decision rules
(incl. Chow and CAC) over the same 12 cost settings with paired bootstrap CIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from kkchurn import metrics as M  # noqa: E402
from kkchurn import modeling as MD  # noqa: E402
from kkchurn import saga as SG  # noqa: E402
from kkchurn.logutil import log, set_log_file  # noqa: E402
from kkchurn.study import FITTERS, em_prior, tune, weighted_qhat  # noqa: E402
from run_paper_exps import COSTS, chow, cost_vec, two_threshold_apply, two_threshold_fit  # noqa: E402

OUT = ROOT / "runs" / "cell2cell"
SEEDS = (11, 22, 33, 44, 55)


def load():
    df = pd.read_csv(ROOT / "data" / "raw" / "cell2cell" / "cell2celltrain.csv")
    assert df["Churn"].isin(["Yes", "No"]).all() and df["CustomerID"].is_unique
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=["CustomerID", "Churn"]).copy()
    X["HandsetPrice"] = pd.to_numeric(X["HandsetPrice"], errors="coerce")
    X["CreditRating"] = X["CreditRating"].astype(str).str.extract(r"^(\d)")[0].astype(float)
    X["ServiceArea"] = X["ServiceArea"].astype(str).str[:3]          # region prefix; full code has 747 levels
    cat = []
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) in ("str", "string"):
            vals = X[c].dropna().unique()
            if set(map(str, vals)) <= {"Yes", "No"}:
                X[c] = (X[c] == "Yes").astype(float)
            else:
                X[c] = pd.Categorical(X[c]).codes.astype(float)
                X.loc[X[c] < 0, c] = np.nan
                cat.append(c)
    return X.astype(float), y, list(X.columns), cat, df["MonthsInService"].to_numpy()


def protocol_split(src, y, seed):
    rng = np.random.default_rng(seed)
    parts = {"dev": [], "calib": [], "thresh": [], "conformal": []}
    fr = np.cumsum([0.60, 0.15, 0.10, 0.15])
    for cls in (0, 1):
        ix = src[y[src] == cls].copy(); rng.shuffle(ix)
        b = np.round(fr * len(ix)).astype(int)
        for k, lo, hi in zip(parts, np.r_[0, b[:-1]], b):
            parts[k].append(ix[lo:hi])
    parts = {k: np.sort(np.concatenate(v)) for k, v in parts.items()}
    dev = parts["dev"].copy(); rng.shuffle(dev)
    va = np.zeros(len(dev), bool)
    for cls in (0, 1):
        d = dev[y[dev] == cls]
        va[np.isin(dev, d[: int(round(0.1 * len(d)))])] = True
    return parts, np.sort(dev[~va]), np.sort(dev[va])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    set_log_file(OUT / "cell2cell_log.txt")
    X, y, feats, cat, tenure = load()
    log(f"Cell2Cell: {len(y):,} labelled customers, churn {y.mean():.4f}, {len(feats)} features ({len(cat)} categorical)")
    n_all = len(y)
    rng = np.random.default_rng(20170331)
    designs = {}
    perm = rng.permutation(n_all)
    tgt_iid = np.zeros(n_all, bool)
    for cls in (0, 1):
        ix = perm[y[perm] == cls]
        tgt_iid[ix[: int(round(0.3 * len(ix)))]] = True
    designs["iid"] = tgt_iid
    q25 = np.quantile(tenure, 0.25)
    designs["shift_tenure"] = tenure <= q25
    Xn = X.to_numpy()
    rows_p, rows_r, rows_b, rows_cov, info = [], [], [], [], {}
    nreps = 200
    for dname, tmask in designs.items():
        src, tgt = np.flatnonzero(~tmask), np.flatnonzero(tmask)
        parts, tr, va = protocol_split(src, y, 20170331)
        info[dname] = dict(n_source=len(src), n_target=len(tgt), churn_source=float(y[src].mean()),
                           churn_target=float(y[tgt].mean()), tenure_cut=float(q25) if dname != "iid" else None)
        log(f"design {dname}: {info[dname]}")
        preds = {}
        for mname in ("logreg", "lightgbm", "xgboost"):
            prm, trials = tune(mname, Xn, y, tr, va, feats, cat, 6 if mname == "logreg" else 12, 20170331)
            pf, pt = [], []
            for s in (SEEDS if mname != "logreg" else SEEDS[:1]):
                m = FITTERS[mname](Xn[tr], y[tr], Xn[va], y[va], feats, cat, prm, s)
                pf.append(m.predict(Xn)); pt.append(m.predict(Xn[tgt]))
                rows_p.append(dict(design=dname, model=mname, seed=s, **M.prob_metrics(y[tgt], pt[-1], 15)))
            preds[mname] = (np.mean(pf, 0), np.mean(pt, 0))
            log(f"  {dname} {mname}: target AP {average(rows_p, dname, mname):.4f}")
        # decision layer on the best model by source-conformal-subset AP (chosen without target labels)
        from sklearn.metrics import average_precision_score
        best = max(preds, key=lambda k: average_precision_score(y[parts["conformal"]], preds[k][0][parts["conformal"]]))
        info[dname]["decision_model"] = best
        pf_raw, pt_raw = preds[best]
        yt = y[tgt]
        sc = MD.Scorer(None, {}, None, None); sc.fit_platt(pf_raw[parts["calib"]], y[parts["calib"]])
        pf, pt = sc.platt(pf_raw), sc.platt(pt_raw)
        pi_src = float(y[parts["calib"]].mean()); pi_em = em_prior(pt, pi_src)
        info[dname].update(pi_src=pi_src, pi_target_em=pi_em, pi_target_true=float(yt.mean()))
        cf, th = parts["conformal"], parts["thresh"]
        cal = MD.fit_conformal(pf[cf], y[cf], 0.1)
        g0 = np.zeros(n_all, int)
        for kind in ("marginal", "mondrian"):
            d, yh, i0, i1 = MD.abstain_conformal(pt, cal, kind)
            met = M.abstention_metrics(yt, d, yh.astype(int), i0, i1)
            rows_cov.append(dict(design=dname, rule=f"{kind} conformal alpha 0.1", target_coverage=0.9,
                                 coverage_all=met["prediction_set_coverage"],
                                 coverage_churners=met["prediction_set_coverage_churners"],
                                 coverage_non_churners=met["prediction_set_coverage_non_churners"],
                                 decided=met["singleton_decision_coverage"], churn_recall_all=met["churn_recall_all_churners"]))
        nt = len(yt)
        W = np.stack([np.bincount(np.random.default_rng(4242 + r).integers(0, nt, nt), minlength=nt).astype(np.float32)
                      for r in range(nreps)])
        for c_fn, c_abs in COSTS:
            rules = {}
            sg = SG.SAGA(False, False, True, c_fn, 1.0, c_abs, threshold_candidates=True).fit(
                pf_raw, y, g0, parts["calib"], cf, th, pt_raw, g0[tgt])
            r = sg.predict(pt_raw, g0[tgt])
            rules["CAC (cost-aware class-wise conformal)"] = (r["decided"], r["yhat"].astype(bool))
            if sg.rule_ == "conformal":
                rows_cov.append(dict(design=dname, rule=f"CAC c_fn={c_fn} c_abs={c_abs}", alpha0=sg.alphas_[0],
                                     alpha1=sg.alphas_[1], coverage_non_churners=float(r["inc0"][yt == 0].mean()),
                                     coverage_churners=float(r["inc1"][yt == 1].mean()),
                                     target_non_churners=1 - sg.alphas_[0], target_churners=1 - sg.alphas_[1]))
            rules["Chow reject rule"] = chow(pt, c_fn, c_abs)
            _, lo, hi = two_threshold_fit(pf[th], y[th], c_fn, c_abs)
            rules["cost-tuned two-threshold band"] = two_threshold_apply(pt, lo, hi)
            d, yh, _, _ = MD.abstain_conformal(pt, cal, "mondrian"); rules["class-conditional conformal alpha 0.1"] = (d, yh)
            d, yh, _, _ = MD.abstain_conformal(pt, cal, "marginal"); rules["marginal conformal alpha 0.1"] = (d, yh)
            s_true = np.where(y[cf] == 1, 1 - pf[cf], pf[cf])
            w = np.where(y[cf] == 1, pi_em / pi_src, (1 - pi_em) / (1 - pi_src))
            q1 = weighted_qhat(s_true, w, pi_em / pi_src, 0.1); q0 = weighted_qhat(s_true, w, (1 - pi_em) / (1 - pi_src), 0.1)
            i1, i0 = (1 - pt) <= q1, pt <= q0
            rules["label-shift weighted conformal"] = (i0 ^ i1, i1 & ~i0)
            cov = float(MD.abstain_conformal(pf[cf], cal, "mondrian")[0].mean())
            tau = MD.matched_confidence_tau(pf[cf], cov)
            rules["confidence abstention, matched"] = MD.abstain_confidence(pt, tau)
            ts = np.linspace(0.005, 0.995, 199)
            t_c = ts[int(np.argmin([cost_vec(y[th], np.ones(len(th), bool), pf[th] >= t, c_fn, c_abs).mean() for t in ts]))]
            rules["cost-optimal threshold"] = (np.ones(nt, bool), pt >= t_c)
            t_f1, _ = MD.f1_opt_threshold(y[th], pf[th]); rules["F1-tuned threshold"] = (np.ones(nt, bool), pt >= t_f1)
            rules["threshold 0.5"] = (np.ones(nt, bool), pt >= 0.5)
            cvs = {k: cost_vec(yt, d, yh.astype(bool), c_fn, c_abs) for k, (d, yh) in rules.items()}
            ref = cvs["CAC (cost-aware class-wise conformal)"]
            for k, cv in cvs.items():
                met = M.abstention_metrics(yt, rules[k][0], rules[k][1].astype(int))
                rows_r.append(dict(design=dname, c_fn=c_fn, c_abs=c_abs, rule=k, cost=cv.mean(),
                                   decided=met["singleton_decision_coverage"], churn_recall_all=met["churn_recall_all_churners"]))
                if k.startswith("CAC"):
                    continue
                bd = (W @ (ref - cv)) / nt
                lo95, hi95 = np.percentile(bd, [2.5, 97.5])
                rows_b.append(dict(design=dname, c_fn=c_fn, c_abs=c_abs, comparison=f"CAC - {k}", diff=float((ref - cv).mean()),
                                   ci95_low=float(lo95), ci95_high=float(hi95), cac_better=bool(hi95 < 0), cac_worse=bool(lo95 > 0)))
        log(f"  {dname}: decision layer done (model {best})")
    pr = pd.DataFrame(rows_p)
    pr.to_csv(OUT / "E9_model_runs.csv", index=False)
    prs = pr.groupby(["design", "model"]).agg(n_seeds=("seed", "nunique"), ap=("average_precision", "mean"), ap_sd=("average_precision", "std"),
                                              auc=("roc_auc", "mean"), log_loss=("log_loss", "mean"), ece=("ece", "mean")).reset_index()
    prs.to_csv(OUT / "E9_model_summary.csv", index=False)
    pd.DataFrame(rows_r).to_csv(OUT / "E9_decision_costs.csv", index=False)
    bt = pd.DataFrame(rows_b); bt.to_csv(OUT / "E9_decision_bootstrap.csv", index=False)
    wtl = bt.groupby(["design", "comparison"]).agg(settings=("diff", "size"), cac_better=("cac_better", "sum"),
                                                   cac_worse=("cac_worse", "sum"), mean_diff=("diff", "mean")).reset_index()
    wtl.to_csv(OUT / "E9_win_tie_loss.csv", index=False)
    pd.DataFrame(rows_cov).to_csv(OUT / "E9_coverage.csv", index=False)
    (OUT / "E9_info.json").write_text(json.dumps(info, indent=2))
    log(f"models:\n{prs.to_string()}\nwin/tie/loss:\n{wtl.to_string()}\ninfo: {json.dumps(info, indent=1)}")


def average(rows, d, m):
    v = [r["average_precision"] for r in rows if r["design"] == d and r["model"] == m]
    return float(np.mean(v))


if __name__ == "__main__":
    main()
