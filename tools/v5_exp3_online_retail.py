"""Exp 3: second real time-ordered dataset, UCI Online Retail II (DOI 10.24432/C5CG6D, CC BY 4.0).

Customers = non-null Customer ID. Purchases = invoices not starting with 'C'; cancellations ('C...') are kept only
as features. Cutoffs are month-ends; a customer is in the cohort at t if they made >= 1 purchase in (t-180d, t];
churn label = no purchase in (t, t+90d]. Features use only records dated <= t.
Protocol per transition (source cutoff t_s -> target t_t = next month-end), mirroring the KKBox study:
  source cohort split stratified 60/15/10/15 dev/calib/selection/conformal (seed 20170331, 10% of dev for early
  stopping); equal random-search budget (12 trials, LR 6) selected on inner-validation log loss; final models with
  seeds 11..55; Platt on calib; decision rules on the seed-averaged Platt probabilities, fitted on source subsets only;
  target labels used only for evaluation. Freshness: target cohort scored with features frozen at t_s (stale) vs t_t.
Bootstrap: 200 paired resamples of target customers (seed 4242).
Label timing: source labels at t_s need purchases up to t_s+90d, i.e. after the target cutoff t_t = t_s+1 month, so
(as with KKBox February labels) this is a retrospective benchmark; a deployable variant needs lag >= 3 months
(--lag 3 runs t_s -> t_s+3 months; labels at t_s then mature exactly at t_t).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V  # noqa: E402

from kkchurn import metrics as M  # noqa: E402
from kkchurn import modeling as MD  # noqa: E402
from kkchurn.study import FITTERS, tune  # noqa: E402
from run_paper_exps import chow, cost_vec, saga_fit, two_threshold_apply, two_threshold_fit, TGRID  # noqa: E402

SRC = V.ROOT / "data" / "external" / "online_retail_ii" / "online_retail_ii.parquet"
LEARNERS = ["logreg", "lightgbm", "xgboost", "catboost"]
WINDOWS = (30, 90, 180, 365)
CAT = ["country_code"]


def load_tx():
    df = pd.read_parquet(SRC)
    # the two Excel sheets overlap on 2010-12-01..2010-12-09 and repeat those rows exactly (every row-pattern count
    # in that window is even); keep one copy of each sheet-duplicated row
    win = (df.InvoiceDate >= "2010-12-01") & (df.InvoiceDate < "2010-12-10")
    w = df[win].astype(str)
    keys = list(df.columns)
    rank = w.groupby(keys).cumcount()
    size = w.groupby(keys)[keys[0]].transform("size")
    keep = pd.Series(True, index=df.index)
    keep[w.index] = (rank < size / 2).to_numpy()
    df = df[keep]
    df = df[df["Customer ID"].notna()].copy()
    df["cid"] = df["Customer ID"].astype(int)
    df["date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
    df["cancel"] = df["Invoice"].astype(str).str.startswith("C")
    df["value"] = df["Quantity"] * df["Price"]
    countries = sorted(df["Country"].astype(str).unique())
    df["country_code"] = df["Country"].astype(str).map({c: i for i, c in enumerate(countries)})
    return df


def features_at(df, t):
    """Aggregates over records dated <= t (purchases and cancellations separately)."""
    d = df[df.date <= t]
    rel = (t - d.date).dt.days
    d = d.assign(rel=rel)
    p, c = d[~d.cancel], d[d.cancel]
    inv = p.groupby(["cid", "Invoice"]).agg(date=("date", "first"), rel=("rel", "first"), value=("value", "sum"),
                                              items=("Quantity", "sum"), lines=("StockCode", "size")).reset_index()
    g = inv.groupby("cid")
    f = pd.DataFrame(dict(n_invoices=g.size(), revenue=g.value.sum(), basket_mean=g.value.mean(), basket_max=g.value.max(),
                          items_mean=g["items"].mean(), lines_mean=g.lines.mean(),
                          days_since_last_purchase=g.rel.min(), days_since_first_purchase=g.rel.max(),
                          n_purchase_days=g.date.nunique()))
    f["n_products"] = p.groupby("cid").StockCode.nunique()
    for w in WINDOWS:
        iw = inv[inv.rel < w].groupby("cid")
        f[f"n_invoices_{w}d"] = iw.size()
        f[f"revenue_{w}d"] = iw.value.sum()
        f[f"items_{w}d"] = iw["items"].sum()
    gaps = inv.sort_values(["cid", "date"]).groupby("cid").date.apply(lambda s: s.diff().dt.days.dropna().mean())
    f["mean_interpurchase_days"] = gaps
    f["n_active_months"] = inv.assign(m=inv.date.dt.to_period("M")).groupby("cid").m.nunique()
    # cancellations / returns
    ic = c.groupby(["cid", "Invoice"]).agg(rel=("rel", "first"), value=("value", "sum")).reset_index()
    gc = ic.groupby("cid")
    f["n_cancel_invoices"] = gc.size()
    f["returned_value"] = -gc.value.sum()
    f["n_cancel_90d"] = ic[ic.rel < 90].groupby("cid").size()
    f["n_cancel_365d"] = ic[ic.rel < 365].groupby("cid").size()
    f["days_since_last_cancel"] = gc.rel.min()
    allrec = d.groupby("cid")
    f["country_code"] = allrec.country_code.agg(lambda s: s.mode().iloc[0])
    f["days_since_first_record"] = allrec.rel.max()
    for col in ["n_cancel_invoices", "returned_value", "n_cancel_90d", "n_cancel_365d"] + \
               [f"{k}_{w}d" for w in WINDOWS for k in ("n_invoices", "revenue", "items")]:
        f[col] = f[col].fillna(0)
    f["return_ratio"] = f.returned_value / f.revenue.where(f.revenue > 0)
    f["has_purchase_history"] = f.n_invoices.notna().astype(float)
    return f


def cohort_at(df, t):
    p = df[~df.cancel]
    act = p[(p.date > t - pd.Timedelta(days=180)) & (p.date <= t)].cid.unique()
    fut = set(p[(p.date > t) & (p.date <= t + pd.Timedelta(days=90))].cid.unique())
    ids = np.sort(act)
    y = np.array([0 if i in fut else 1 for i in ids])
    return ids, y


def X_for(F, ids, feats):
    return F.reindex(ids)[feats].to_numpy(dtype=float)


def splits(y, seed=20170331):
    return MD.february_splits(y, {"dev": 0.60, "calib": 0.15, "thresh": 0.10, "conformal": 0.15}, seed, 0.10)


def fast_boot_ap(y, s, W):
    from v5_exp6_restricted_freshness import fast_ap, fast_ap_prep
    o, last = fast_ap_prep(y, s)
    return np.array([fast_ap(y, w, o, last) for w in W])


def run_transition(df, t_s, t_t, feats, log, out):
    ids_s, y_s = cohort_at(df, t_s)
    ids_t, y_t = cohort_at(df, t_t)
    F_s, F_t = features_at(df, t_s), features_at(df, t_t)
    Xs, Xt, Xt_stale = X_for(F_s, ids_s, feats), X_for(F_t, ids_t, feats), X_for(F_s, ids_t, feats)
    returning = np.isin(ids_t, ids_s)
    idx, tr, va = splits(y_s)
    info = dict(source_cutoff=str(t_s.date()), target_cutoff=str(t_t.date()), n_source=len(y_s), churn_source=float(y_s.mean()),
                n_target=len(y_t), churn_target=float(y_t.mean()), target_share_in_source_cohort=float(returning.mean()),
                target_share_without_history_at_source=float(np.isnan(Xt_stale[:, feats.index("n_invoices")]).mean()),
                source_label_window_end=str((t_s + pd.Timedelta(days=90)).date()),
                source_labels_mature_before_target_cutoff=bool(t_s + pd.Timedelta(days=90) <= t_t),
                **{f"n_{k}": int(len(v)) for k, v in idx.items()})
    log(f"transition {info['source_cutoff']} -> {info['target_cutoff']}: {json.dumps(info)}")
    n = len(y_t)
    rng = np.random.default_rng(4242)
    W = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(200)]
    Wm = np.stack(W)
    prob_rows, fresh_rows, dec_rows = [], [], []
    preds = {}
    for m in LEARNERS:
        t0 = time.time()
        prm, trials = tune(m, Xs, y_s, tr, va, feats, CAT, 12 if m != "logreg" else 6, 20170331)
        ps_, pt_, pst_ = [], [], []
        for s in (V.SEEDS if m != "logreg" else V.SEEDS[:1]):
            mod = FITTERS[m](Xs[tr], y_s[tr], Xs[va], y_s[va], feats, CAT, prm, s)
            ps_.append(mod.predict(Xs)); pt_.append(mod.predict(Xt)); pst_.append(mod.predict(Xt_stale))
            met = M.prob_metrics(y_t, pt_[-1], 15)
            prob_rows.append(dict(**info, learner=m, seed=s, subgroup="all", **met))
            for g, msk in [("returning", returning), ("new_to_cohort", ~returning)]:
                if msk.sum() > 0:
                    prob_rows.append(dict(**info, learner=m, seed=s, subgroup=g, **M.prob_metrics(y_t[msk], pt_[-1][msk], 15)))
        pf_raw, pm_raw, pst = np.mean(ps_, 0), np.mean(pt_, 0), np.mean(pst_, 0)
        preds[m] = (pf_raw, pm_raw)
        prob_rows.append(dict(**info, learner=m, seed="seed-avg", subgroup="all", **M.prob_metrics(y_t, pm_raw, 15),
                              tuned_params=json.dumps(prm)))
        # freshness (seed-averaged)
        from sklearn.metrics import average_precision_score as aps
        ap_f, ap_st = aps(y_t, pm_raw), aps(y_t, pst)
        bd = fast_boot_ap(y_t, pst, W) - fast_boot_ap(y_t, pm_raw, W)
        hist = ~np.isnan(Xt_stale[:, feats.index("n_invoices")])
        r = dict(**info, learner=m, ap_fresh=ap_f, ap_stale=ap_st, delta_ap=ap_st - ap_f,
                 ci95_low=float(np.percentile(bd, 2.5)), ci95_high=float(np.percentile(bd, 97.5)))
        if hist.sum() > 10 and 0 < y_t[hist].mean() < 1:
            r.update(n_with_history_at_source=int(hist.sum()), delta_ap_history_at_both=aps(y_t[hist], pst[hist]) - aps(y_t[hist], pm_raw[hist]))
        fresh_rows.append(r)
        log(f"  {m}: params {prm}; target AP fresh {ap_f:.4f} stale {ap_st:.4f} ({time.time() - t0:.0f}s)")
        # decisions
        calib, th, cf = idx["calib"], idx["thresh"], idx["conformal"]
        sc = V.platt_fit(pf_raw[calib], y_s[calib])
        pf, pm = sc.platt(pf_raw), sc.platt(pm_raw)
        cal = MD.fit_conformal(pf[cf], y_s[cf], 0.10)
        zeros_s, zeros_t = np.zeros(len(y_s), int), np.zeros(n, int)
        for c_fn, c_abs in V.COSTS:
            rules = {}
            sg = saga_fit(pf_raw, y_s, zeros_s, calib, cf, th, pm_raw, zeros_t, c_fn, c_abs)
            rr = sg.predict(pm_raw, zeros_t)
            rules["CAC"] = (rr["decided"], rr["yhat"].astype(bool))
            rules["Chow"] = chow(pm, c_fn, c_abs)
            _, lo, hi = two_threshold_fit(pf[th], y_s[th], c_fn, c_abs)
            rules["two-threshold"] = two_threshold_apply(pm, lo, hi)
            est = [cost_vec(y_s[th], np.ones(len(th), bool), pf[th] >= t, c_fn, c_abs).mean() for t in TGRID]
            rules["cost-optimal threshold"] = (np.ones(n, bool), pm >= TGRID[int(np.argmin(est))])
            d_, yh, _, _ = MD.abstain_conformal(pm, cal, "marginal"); rules["marginal conformal a=0.10"] = (d_, yh)
            d_, yh, _, _ = MD.abstain_conformal(pm, cal, "mondrian"); rules["class-conditional conformal a=0.10"] = (d_, yh)
            rules["review-all"] = (np.zeros(n, bool), np.zeros(n, bool))
            cv = {k: cost_vec(y_t, d_, yh.astype(bool), c_fn, c_abs) for k, (d_, yh) in rules.items()}
            for k, v in cv.items():
                row = dict(source_cutoff=info["source_cutoff"], target_cutoff=info["target_cutoff"], learner=m, c_fn=c_fn,
                           c_abs=c_abs, rule=k, cost=float(v.mean()), decided=float(rules[k][0].mean()))
                if k != "CAC":
                    bd = (Wm @ (cv["CAC"] - v)) / n
                    row.update(cac_minus_rule=float(cv["CAC"].mean() - v.mean()), ci95_low=float(np.percentile(bd, 2.5)),
                               ci95_high=float(np.percentile(bd, 97.5)),
                               ci90_low=float(np.percentile(bd, 5)), ci90_high=float(np.percentile(bd, 95)))
                else:
                    row.update(cac_rule=sg.rule_)
                dec_rows.append(row)
    return prob_rows, fresh_rows, dec_rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, default=1, help="months between source and target cutoff")
    ap.add_argument("--first", default="2010-06-30")
    ap.add_argument("--last-target", default="2011-08-31")
    a = ap.parse_args()
    out = V.OUT / "3_online_retail_ii" / f"lag{a.lag}"
    out.mkdir(parents=True, exist_ok=True)
    log = V.Logger(out / "log.txt")
    df = load_tx()
    log(f"Online Retail II: {len(df):,} rows with Customer ID, {df.cid.nunique():,} customers, "
        f"dates {df.date.min().date()}..{df.date.max().date()}; cancellation rows {int(df.cancel.sum()):,}")
    data_end = df.date.max()
    cut = pd.date_range(a.first, a.last_target, freq="ME")
    assert cut[-1] + pd.Timedelta(days=90) <= data_end, "last target labels not fully observed"
    feats = None
    P, Fr, D, I = [], [], [], []
    # cohort sizes for every cutoff
    for t in cut:
        ids, y = cohort_at(df, t)
        I.append(dict(cutoff=str(t.date()), n=len(ids), churn_rate=float(y.mean()), label_window_end=str((t + pd.Timedelta(days=90)).date())))
    pd.DataFrame(I).to_csv(out / "cohorts.csv", index=False)
    log(pd.DataFrame(I).to_string())
    feats = [c for c in features_at(df, cut[0]).columns]
    log(f"{len(feats)} features: {feats}")
    infos = []
    for i in range(len(cut) - a.lag):
        p, f, d, info = run_transition(df, cut[i], cut[i + a.lag], feats, log, out)
        P += p; Fr += f; D += d; infos.append(info)
        pd.DataFrame(P).to_csv(out / "prob_metrics_runs.csv", index=False)
        pd.DataFrame(Fr).to_csv(out / "freshness.csv", index=False)
        pd.DataFrame(D).to_csv(out / "decision_costs.csv", index=False)
        pd.DataFrame(infos).to_csv(out / "transitions.csv", index=False)
    P, Fr, D = pd.DataFrame(P), pd.DataFrame(Fr), pd.DataFrame(D)
    # summaries across transitions
    ps = P[(P.seed != "seed-avg") & (P.subgroup == "all")].groupby(["learner", "source_cutoff"]).average_precision.mean().reset_index()
    s1 = ps.groupby("learner").average_precision.agg(["mean", "std", "min", "max", "count"]).reset_index()
    sa = P[(P.seed == "seed-avg")].groupby("learner")[["average_precision", "roc_auc", "log_loss", "brier"]].agg(["mean", "std"])
    sa.columns = ["_".join(c) for c in sa.columns]
    sa = sa.reset_index()
    sa.to_csv(out / "summary_prob_seedavg_across_transitions.csv", index=False)
    s1.to_csv(out / "summary_ap_seedmean_across_transitions.csv", index=False)
    sf = Fr.groupby("learner").agg(delta_ap_mean=("delta_ap", "mean"), delta_ap_sd=("delta_ap", "std"),
                                   transitions=("delta_ap", "size"), ci_excludes_zero_negative=("ci95_high", lambda v: int((v < 0).sum())),
                                   delta_ap_hist_mean=("delta_ap_history_at_both", "mean")).reset_index()
    sf.to_csv(out / "summary_freshness.csv", index=False)
    sd = D.groupby(["rule"]).agg(mean_cost=("cost", "mean")).reset_index()
    best = D.groupby(["source_cutoff", "learner", "c_fn", "c_abs"]).cost.transform("min")
    D["is_best"] = np.isclose(D.cost, best)
    sd = D.groupby("rule").agg(mean_cost=("cost", "mean"), times_lowest=("is_best", "sum"), settings=("cost", "size")).reset_index()
    cmp = D[D.rule != "CAC"].groupby("rule").agg(mean_cac_minus_rule=("cac_minus_rule", "mean"),
                                                 cac_better=("ci95_high", lambda v: int((v < 0).sum())),
                                                 cac_worse=("ci95_low", lambda v: int((v > 0).sum())),
                                                 settings=("cac_minus_rule", "size")).reset_index()
    eq = D[D.rule == "Chow"].assign(equiv_0005=lambda x: (x.ci90_low > -0.005) & (x.ci90_high < 0.005))
    cmp = cmp.merge(pd.DataFrame([dict(rule="Chow", tost_equivalent_m0005=int(eq.equiv_0005.sum()))]), on="rule", how="left")
    sd.to_csv(out / "summary_decision_rules.csv", index=False)
    cmp.to_csv(out / "summary_cac_vs_rules.csv", index=False)
    pc = D.pivot_table(index=["c_fn", "c_abs"], columns="rule", values="cost", aggfunc="mean")
    pc.to_csv(out / "summary_cost_by_setting.csv")
    log(f"AP across transitions (seed-mean):\n{s1.to_string()}\nseed-avg:\n{sa.to_string()}\nfreshness:\n{sf.to_string()}\n"
        f"rules:\n{sd.to_string()}\nCAC vs rules:\n{cmp.to_string()}\ncost by setting:\n{pc.to_string()}")


if __name__ == "__main__":
    main()
