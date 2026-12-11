"""Extended study (paper phase), run after or independently of the main benchmark:

E1  feature-group ablation: transactions (T), +members (M), +user_logs (L)
E2  model comparison with an equal random-search budget: LR, LightGBM, XGBoost, CatBoost, FT-Transformer;
    final models refitted with several seeds; paired bootstrap + DeLong tests on March
E3  drift February -> March (PSI per feature, prevalence, cohort mix) and feature staleness
    (March scored with features frozen at 2017-01-31 vs 2017-02-28)
E4  conformal abstention variants (marginal, label-Mondrian, label x cohort Mondrian, label-shift weighted with
    priors estimated from unlabeled March scores), cost-sensitive selective risk
E5  SHAP on the final LightGBM

Labels: official train.csv / train_v2.csv only. Every choice is fitted on February subsets and frozen before March.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from . import metrics as M
from . import modeling as MD
from .config import Paths
from .features import build_cohort, build_snapshot, id_in
from .logutil import log, set_log_file
from .preflight import OPTIONAL, read_and_check_labels, resolve_sources
from .transactions import Hasher, convert_transactions, decide_v2
from . import userlogs as UL

CAT_T = ["last_payment_method_id"]
CAT_M = ["mb_city", "mb_registered_via"]


# ====================================================================== data
def prepare(cfg) -> SimpleNamespace:
    P = Paths(cfg)
    P.make()
    set_log_file(P.out_dir / "study_log.txt")
    ctx = SimpleNamespace(cfg=cfg, paths=P)
    feb_cut, mar_cut = dt.date.fromisoformat(cfg["feb_cutoff"]), dt.date.fromisoformat(cfg["mar_cutoff"])
    frac = cfg["smoke_sample_fraction"] if cfg["run_mode"] == "smoke" else 1.0
    hasher = Hasher(frac, cfg["sample_hash_seed"], cfg["n_buckets"], cfg["bucket_hash_seed"])
    ctx.feb_cut, ctx.mar_cut, ctx.hasher = feb_cut, mar_cut, hasher
    root, sources, _ = resolve_sources(P.input_root, P.excluded_roots(), P.extract_dir, cfg.get("dataset_root_override"))
    ctx.sources = sources

    def labels(name):
        df = read_and_check_labels(sources[name]["csv_path"])
        return df.filter(pl.Series(hasher.sample_mask(df["msno"]))).sort("msno")

    feb_l, mar_l = labels("train.csv"), labels("train_v2.csv")
    stats_ = {}
    for name in ["transactions.csv"] + [n for n in OPTIONAL if n in sources]:
        stats_[name] = convert_transactions(sources[name], P.bucket_dir / name.replace(".csv", ""), hasher,
                                            cfg["csv_block_bytes"])
    v2 = decide_v2(stats_, feb_cut, mar_cut, cfg["use_transactions_v2"], P.bucket_dir, cfg["n_buckets"])
    use_v2 = v2["use_transactions_v2"]
    snaps = {}
    for tag, cut in [("feb", feb_cut), ("mar", mar_cut)]:
        snaps[tag], _ = build_snapshot(cut, P.bucket_dir, cfg["n_buckets"], use_v2, P.feat_dir)
    feb = build_cohort(feb_l, snaps["feb"], "February")
    mar = id_in(build_cohort(mar_l, snaps["mar"], "March"), feb, "returning_id")
    mar_stale = id_in(build_cohort(mar_l, snaps["feb"], "March (stale features at Feb cutoff)"), feb, "returning_id")
    t_feats = [c for c in feb.columns if c not in ("msno", "is_churn")]

    # ---- members
    ext = P.extract_dir

    def find_extra(name):
        hits = [p for p in P.input_root.rglob(name) if not any(p.resolve().is_relative_to(r.resolve()) for r in P.excluded_roots())]
        if hits:
            return hits[0]
        return next(ext.glob(f"{name}_*/{name}"), None)

    members_csv = find_extra("members_v3.csv")
    m_feats = []
    if members_csv:
        for name, cut in [("feb", feb_cut), ("mar", mar_cut)]:
            mf = UL.member_features(members_csv, cut)
            if name == "feb":
                feb = feb.join(mf, on="msno", how="left")
                mar_stale = mar_stale.join(mf, on="msno", how="left")
            else:
                mar = mar.join(mf, on="msno", how="left")
        m_feats = [c for c in feb.columns if c.startswith("mb_")]
        log(f"members_v3: {members_csv}; Feb coverage {feb['mb_city'].is_not_null().mean():.4f}")
    else:
        log("members_v3.csv not extracted; skipping member features (run tools/extract_extra.py)")

    # ---- user_logs
    ul_csv = find_extra("user_logs.csv")
    l_feats = []
    if ul_csv:
        ids = pl.concat([feb_l["msno"], mar_l["msno"]]).unique()
        lo, hi = UL.log_window(feb_cut, mar_cut)
        st = UL.convert_user_logs(ul_csv, P.work_root / "buckets" / cfg["run_name"] / "user_logs", hasher, ids, lo, hi)
        log(f"user_logs: {json.dumps(st)}")
        ctx.user_logs_stats = st
        if st["max_date"] < int(mar_cut.strftime("%Y%m%d")):
            log(f"WARNING user_logs.csv ends {st['max_date']} before the March cutoff")
        lsn = {}
        for tag, cut in [("feb", feb_cut), ("mar", mar_cut)]:
            lsn[tag] = pl.read_parquet(UL.build_log_snapshot(cut, P.work_root / "buckets" / cfg["run_name"] / "user_logs",
                                                             cfg["n_buckets"], P.feat_dir / f"user_logs_{cut}.parquet"))
        feb = feb.join(lsn["feb"], on="msno", how="left")
        mar = mar.join(lsn["mar"], on="msno", how="left")
        mar_stale = mar_stale.join(lsn["feb"], on="msno", how="left")
        l_feats = [c for c in lsn["feb"].columns if c != "msno"]
    else:
        log("user_logs.csv not extracted; skipping listening features")
    ctx.feb, ctx.mar, ctx.mar_stale = feb, mar, mar_stale
    ctx.groups = {"T": t_feats, "M": m_feats, "L": l_feats}
    ctx.cat = [c for c in CAT_T + CAT_M if c in t_feats + m_feats]
    ctx.y_feb = feb["is_churn"].to_numpy().astype(int)
    ctx.y_mar = mar["is_churn"].to_numpy().astype(int)
    ctx.returning = mar["returning_id"].to_numpy().astype(bool)
    ctx.idx, ctx.dev_tr, ctx.dev_va = MD.february_splits(ctx.y_feb, cfg["split_fractions"], cfg["master_seed"],
                                                         cfg["lgb_inner_valid_frac"])
    log(f"feature groups: T={len(t_feats)} M={len(m_feats)} L={len(l_feats)}")
    return ctx


def X_of(df: pl.DataFrame, feats) -> np.ndarray:
    return df.select([pl.col(c).cast(pl.Float64) for c in feats]).to_numpy()


# ====================================================================== models
def fit_lgb(Xtr, ytr, Xva, yva, feats, cat, params, seed, rounds=3000, es=100):
    import lightgbm as lgb
    p = dict(objective="binary", metric="binary_logloss", verbose=-1, seed=seed, bagging_seed=seed,
             feature_fraction_seed=seed, data_random_seed=seed, **params)
    dtr = lgb.Dataset(Xtr, ytr, feature_name=list(feats), categorical_feature=[c for c in cat if c in feats], free_raw_data=False)
    b = lgb.train(p, dtr, rounds, valid_sets=[lgb.Dataset(Xva, yva, reference=dtr)],
                  callbacks=[lgb.early_stopping(es, verbose=False), lgb.log_evaluation(0)])
    return SimpleNamespace(predict=lambda X: b.predict(X, num_iteration=b.best_iteration), raw=b, best_iter=b.best_iteration)


def fit_xgb(Xtr, ytr, Xva, yva, feats, cat, params, seed, rounds=3000, es=100):
    import xgboost as xgb
    clf = xgb.XGBClassifier(n_estimators=rounds, early_stopping_rounds=es, eval_metric="logloss", tree_method="hist",
                            random_state=seed, n_jobs=-1, **params)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return SimpleNamespace(predict=lambda X: clf.predict_proba(X)[:, 1], raw=clf, best_iter=clf.best_iteration)


def fit_cat(Xtr, ytr, Xva, yva, feats, cat, params, seed, rounds=3000, es=100):
    from catboost import CatBoostClassifier, Pool
    ci = [i for i, f in enumerate(feats) if f in cat]

    def pool(X, y=None):
        df = pd.DataFrame(X, columns=feats)
        for f in cat:
            if f in df:
                df[f] = df[f].fillna(-1).astype(int).astype(str)
        return Pool(df, y, cat_features=ci)

    clf = CatBoostClassifier(iterations=rounds, od_type="Iter", od_wait=es, eval_metric="Logloss", random_seed=seed,
                             verbose=False, thread_count=-1, **params)
    clf.fit(pool(Xtr, ytr), eval_set=pool(Xva, yva), use_best_model=True)
    return SimpleNamespace(predict=lambda X: clf.predict_proba(pool(X))[:, 1], raw=clf, best_iter=clf.get_best_iteration())


def fit_lr(Xtr, ytr, Xva, yva, feats, cat, params, seed, **_):
    m = MD.make_logreg(feats, [c for c in cat if c in feats], params.get("C", 1.0)).fit(Xtr, ytr)
    return SimpleNamespace(predict=lambda X: m.predict_proba(X)[:, 1], raw=m, best_iter=None)


def fit_ftt(Xtr, ytr, Xva, yva, feats, cat, params, seed, **_):
    from .tabular_nn import FTTransformerClassifier
    m = FTTransformerClassifier(feats, [c for c in cat if c in feats], seed=seed, **params)
    m.fit(Xtr, ytr, Xva, yva, log=log)
    return SimpleNamespace(predict=lambda X: m.predict_proba(X)[:, 1], raw=m, best_iter=len(m.history_))


FITTERS = {"logreg": fit_lr, "lightgbm": fit_lgb, "xgboost": fit_xgb, "catboost": fit_cat, "ft_transformer": fit_ftt}


def sample_params(model, rng):
    u = lambda a, b: float(rng.uniform(a, b))
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    if model == "logreg":
        return dict(C=lu(1e-3, 10))
    if model == "lightgbm":
        return dict(learning_rate=lu(0.02, 0.15), num_leaves=int(rng.integers(15, 256)),
                    min_child_samples=int(rng.integers(20, 500)), feature_fraction=u(0.5, 1.0),
                    bagging_fraction=u(0.5, 1.0), bagging_freq=1, lambda_l2=lu(1e-3, 10), num_threads=0)
    if model == "xgboost":
        return dict(learning_rate=lu(0.02, 0.15), max_depth=int(rng.integers(4, 11)),
                    min_child_weight=lu(1, 100), subsample=u(0.5, 1.0), colsample_bytree=u(0.5, 1.0),
                    reg_lambda=lu(1e-3, 10), max_bin=256)
    if model == "catboost":
        return dict(learning_rate=lu(0.03, 0.2), depth=int(rng.integers(4, 10)), l2_leaf_reg=lu(1, 20),
                    bootstrap_type="Bernoulli", subsample=u(0.5, 1.0))
    if model == "ft_transformer":
        return dict(d=int(rng.choice([64, 96, 128, 192])), n_blocks=int(rng.integers(1, 4)), lr=lu(3e-5, 3e-4),
                    weight_decay=lu(1e-6, 1e-3), attn_dropout=u(0.0, 0.3), ffn_dropout=u(0.0, 0.3), batch=1024,
                    max_epochs=10, patience=2)
    raise KeyError(model)


def tune(model, X, y, tr, va, feats, cat, n_trials, seed, max_tune_rows=None):
    """Random search with a fixed number of trials per model (equal budget); selects by inner-validation log loss."""
    rng = np.random.default_rng(seed)
    trials = []
    trs = tr
    if max_tune_rows and len(tr) > max_tune_rows:
        trs = np.sort(np.random.default_rng(seed).choice(tr, max_tune_rows, replace=False))
    for t in range(n_trials):
        prm = sample_params(model, rng)
        t0 = time.time()
        m = FITTERS[model](X[trs], y[trs], X[va], y[va], feats, cat, prm, seed)
        ll = log_loss(y[va], np.clip(m.predict(X[va]), 1e-7, 1 - 1e-7), labels=[0, 1])
        trials.append(dict(model=model, trial=t, params=json.dumps(prm), valid_logloss=ll, best_iter=m.best_iter,
                           seconds=round(time.time() - t0, 1)))
        log(f"  tune {model} trial {t}: valid log loss {ll:.5f} ({time.time() - t0:.0f}s) {prm}")
    best = min(trials, key=lambda r: r["valid_logloss"])
    return json.loads(best["params"]), trials


# ====================================================================== statistics
def delong_auc_test(y, p1, p2):
    """DeLong test for two correlated ROC AUCs (fast midrank version, Sun & Xu 2014)."""
    pos, neg = p1[y == 1], p1[y == 0]
    m, n = len(pos), len(neg)

    def comps(p):
        pp, pn = p[y == 1], p[y == 0]
        allr = stats.rankdata(np.r_[pp, pn])
        tx, ty = stats.rankdata(pp), stats.rankdata(pn)
        auc = (allr[:m].sum() - m * (m + 1) / 2) / (m * n)
        v10 = (allr[:m] - tx) / n
        v01 = 1 - (allr[m:] - ty) / m
        return auc, v10, v01

    a1, v10a, v01a = comps(p1)
    a2, v10b, v01b = comps(p2)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    s = s10 / m + s01 / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (a1 - a2) / np.sqrt(var) if var > 0 else np.nan
    return dict(auc1=a1, auc2=a2, diff=a1 - a2, z=z, p_value=2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan)


def psi(a, b, bins=10):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.r_[edges, np.inf, -np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    pa_ = np.histogram(a, edges)[0] / len(a) + 1e-6
    pb_ = np.histogram(b, edges)[0] / len(b) + 1e-6
    return float(np.sum((pb_ - pa_) * np.log(pb_ / pa_)))


def em_prior(p, prior_src, iters=200, tol=1e-8):
    """Saerens-Latinne-Decaestecker EM estimate of the target churn rate from unlabeled target probabilities."""
    q = prior_src
    for _ in range(iters):
        w1, w0 = q / prior_src, (1 - q) / (1 - prior_src)
        post = p * w1 / (p * w1 + (1 - p) * w0)
        qn = float(post.mean())
        if abs(qn - q) < tol:
            break
        q = qn
    return q


def prior_adjust(p, prior_src, prior_tgt):
    w1, w0 = prior_tgt / prior_src, (1 - prior_tgt) / (1 - prior_src)
    return p * w1 / (p * w1 + (1 - p) * w0)


def weighted_qhat(scores, weights, w_test, alpha):
    """Weighted split-conformal quantile (Tibshirani et al. 2019) for a test point of weight w_test."""
    o = np.argsort(scores)
    s, w = scores[o], weights[o]
    cw = np.cumsum(w) / (w.sum() + w_test)
    k = np.searchsorted(cw, 1 - alpha)
    return 1.0 if k >= len(s) else float(s[k])


def cost_of(y, decided, yhat, c_fn, c_fp, c_abs):
    fn = ((~decided) * 0 + (decided & (yhat == 0) & (y == 1))).sum()
    fp = (decided & (yhat == 1) & (y == 0)).sum()
    ab = (~decided).sum()
    return float((c_fn * fn + c_fp * fp + c_abs * ab) / len(y))


# ====================================================================== experiments
def run_study(cfg, models=("logreg", "lightgbm", "xgboost", "catboost", "ft_transformer"), n_trials=12, seeds=(11, 22, 33, 44, 55),
              ablation_seeds=(11, 22, 33), max_tune_rows=None, skip_ftt=False, resume=False):
    ctx = prepare(cfg)
    P, out = ctx.paths, ctx.paths.out_dir
    feb, mar, mar_stale, y_feb, y_mar = ctx.feb, ctx.mar, ctx.mar_stale, ctx.y_feb, ctx.y_mar
    idx, tr, va = ctx.idx, ctx.dev_tr, ctx.dev_va
    ece_bins = cfg["ece_bins"]
    G = ctx.groups
    all_feats = G["T"] + G["M"] + G["L"]
    lgb_default = dict(learning_rate=0.05, num_leaves=63, min_child_samples=100, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=0)
    summary = dict(feature_groups={k: len(v) for k, v in G.items()}, n_feb=len(y_feb), n_mar=len(y_mar))

    def march_metrics(p, y=y_mar, mask=None):
        if mask is not None:
            p, y = p[mask], y[mask]
        return M.prob_metrics(y, p, ece_bins)

    # ---------------------------------------------------------------- E1 feature-group ablation (LightGBM)
    log("=" * 20 + " E1 feature-group ablation " + "=" * 20)
    combos = [("T", G["T"])]
    if G["M"]:
        combos.append(("T+M", G["T"] + G["M"]))
    if G["L"]:
        combos.append(("T+L", G["T"] + G["L"]))
    if G["M"] and G["L"]:
        combos.append(("T+M+L", all_feats))
    rows = []
    if resume and (out / "E1_feature_ablation_runs.csv").exists():
        prev = pd.read_csv(out / "E1_feature_ablation_runs.csv")
        if set(prev.feature_set) == {n for n, _ in combos}:
            rows = prev.to_dict("records")
            combos = []
            log("  resume: reusing E1 results")
    for name, feats in combos:
        Xf, Xm = X_of(feb, feats), X_of(mar, feats)
        for s in ablation_seeds:
            m = fit_lgb(Xf[tr], y_feb[tr], Xf[va], y_feb[va], feats, ctx.cat, lgb_default, s)
            pm = m.predict(Xm)
            for g, msk in [("all", None), ("returning_ids", ctx.returning), ("unseen_ids", ~ctx.returning)]:
                rows.append(dict(feature_set=name, n_features=len(feats), seed=s, subgroup=g, **march_metrics(pm, mask=msk)))
        log(f"  {name}: AP {np.mean([r['average_precision'] for r in rows if r['feature_set'] == name and r['subgroup'] == 'all']):.4f}")
    e1 = pd.DataFrame(rows)
    e1.to_csv(out / "E1_feature_ablation_runs.csv", index=False)
    e1s = e1.groupby(["feature_set", "subgroup"]).agg(n_features=("n_features", "first"),
                                                       ap_mean=("average_precision", "mean"), ap_sd=("average_precision", "std"),
                                                       auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std"),
                                                       logloss_mean=("log_loss", "mean"), brier_mean=("brier", "mean"),
                                                       ece_mean=("ece", "mean")).reset_index()
    e1s.to_csv(out / "E1_feature_ablation_summary.csv", index=False)
    log(f"E1:\n{e1s.to_string()}")

    # ---------------------------------------------------------------- E2 model comparison
    log("=" * 20 + " E2 model comparison (equal random-search budget) " + "=" * 20)
    feats = all_feats
    Xf, Xm, Xs = X_of(feb, feats), X_of(mar, feats), X_of(mar_stale, feats)
    ctx.feats, ctx.Xf, ctx.Xm = feats, Xf, Xm
    if skip_ftt:
        models = [m for m in models if m != "ft_transformer"]
    tuned, trials = {}, []
    tp = out / "E2_tuned_params.json"
    if resume and tp.exists():
        prev = json.loads(tp.read_text())
        old_trials = pd.read_csv(out / "E2_tuning_trials.csv") if (out / "E2_tuning_trials.csv").exists() else pd.DataFrame()
        for mname in models:
            if mname in prev:
                tuned[mname] = prev[mname]
                log(f"  resume: reusing tuned params for {mname}: {prev[mname]}")
                trials += old_trials[old_trials.model == mname].to_dict("records") if len(old_trials) else []
    for mname in models:
        if mname in tuned:
            continue
        prm, tr_ = tune(mname, Xf, y_feb, tr, va, feats, ctx.cat, n_trials if mname != "logreg" else min(n_trials, 6),
                        cfg["master_seed"], max_tune_rows)
        tuned[mname] = prm
        trials += tr_
    pd.DataFrame(trials).to_csv(out / "E2_tuning_trials.csv", index=False)
    (out / "E2_tuned_params.json").write_text(json.dumps(tuned, indent=2))
    preds_feb, preds_mar, preds_stale, rows = {}, {}, {}, []
    for mname in models:
        pf, pm, ps = [], [], []
        for s in (seeds if mname != "logreg" else seeds[:1]):
            cache = out / "cache" / f"{mname}_seed{s}.npz"
            key = hashlib.sha1(json.dumps(tuned[mname], sort_keys=True).encode()).hexdigest()
            hit = False
            if resume and cache.exists():
                z = np.load(cache, allow_pickle=False)
                if str(z["key"]) == key and len(z["pf"]) == len(y_feb) and len(z["pm"]) == len(y_mar):
                    pf.append(z["pf"]); pm.append(z["pm"]); ps.append(z["ps"]); hit = True
                    log(f"  resume: cached predictions for {mname} seed {s}")
            if not hit:
                m = FITTERS[mname](Xf[tr], y_feb[tr], Xf[va], y_feb[va], feats, ctx.cat, tuned[mname], s)
                pf.append(m.predict(Xf)); pm.append(m.predict(Xm)); ps.append(m.predict(Xs))
                cache.parent.mkdir(exist_ok=True)
                np.savez(cache, pf=pf[-1], pm=pm[-1], ps=ps[-1], key=key)
                if mname == "lightgbm":
                    m.raw.save_model(str(out / "cache" / f"lightgbm_seed{s}.txt"), num_iteration=m.best_iter)
            for g, msk in [("all", None), ("returning_ids", ctx.returning), ("unseen_ids", ~ctx.returning)]:
                rows.append(dict(model=mname, seed=s, subgroup=g, **march_metrics(pm[-1], mask=msk)))
            log(f"  {mname} seed {s}: March AP {rows[-3]['average_precision']:.4f} AUC {rows[-3]['roc_auc']:.4f}")
            if mname == "lightgbm" and s == seeds[0]:
                import lightgbm as lgb
                ctx.lgb_model = SimpleNamespace(raw=lgb.Booster(model_file=str(out / "cache" / f"lightgbm_seed{s}.txt")))
        preds_feb[mname], preds_mar[mname], preds_stale[mname] = pf, pm, ps
    e2 = pd.DataFrame(rows)
    e2.to_csv(out / "E2_model_runs.csv", index=False)
    e2s = e2.groupby(["model", "subgroup"]).agg(n_seeds=("seed", "nunique"), ap_mean=("average_precision", "mean"),
                                                 ap_sd=("average_precision", "std"), auc_mean=("roc_auc", "mean"),
                                                 auc_sd=("roc_auc", "std"), logloss_mean=("log_loss", "mean"),
                                                 brier_mean=("brier", "mean"), ece_mean=("ece", "mean")).reset_index()
    e2s.to_csv(out / "E2_model_summary.csv", index=False)
    log(f"E2:\n{e2s.to_string()}")
    # seed-averaged ensembles per model, tests vs the best
    ens_m = {k: np.mean(v, axis=0) for k, v in preds_mar.items()}
    ens_f = {k: np.mean(v, axis=0) for k, v in preds_feb.items()}
    ens_s = {k: np.mean(v, axis=0) for k, v in preds_stale.items()}
    ap_ens = {k: average_precision_score(y_mar, v) for k, v in ens_m.items()}
    best = max(ap_ens, key=ap_ens.get)
    tests = []
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    B = cfg["bootstrap_reps"]
    boot_ix = [rng.integers(0, len(y_mar), len(y_mar)) for _ in range(B)]
    for k in ens_m:
        if k == best:
            continue
        dl = delong_auc_test(y_mar, ens_m[best], ens_m[k])
        d = [average_precision_score(y_mar[ix], ens_m[best][ix]) - average_precision_score(y_mar[ix], ens_m[k][ix]) for ix in boot_ix]
        tests.append(dict(reference=best, other=k, ap_ref=ap_ens[best], ap_other=ap_ens[k], ap_diff=ap_ens[best] - ap_ens[k],
                          ap_diff_ci95_low=np.percentile(d, 2.5), ap_diff_ci95_high=np.percentile(d, 97.5),
                          ap_bootstrap_p_two_sided=float(min(1, 2 * min(np.mean(np.array(d) <= 0), np.mean(np.array(d) >= 0)))),
                          auc_ref=dl["auc1"], auc_other=dl["auc2"], delong_z=dl["z"], delong_p=dl["p_value"], bootstrap_reps=B,
                          note="seed-averaged predictions; paired over March customers (within-March sampling uncertainty only)"))
    e2t = pd.DataFrame(tests)
    if len(e2t):  # Holm correction across the comparisons with the reference model
        for col in ("delong_p", "ap_bootstrap_p_two_sided"):
            order = np.argsort(e2t[col].to_numpy())
            k = len(order)
            adj = np.maximum.accumulate([min(1, (k - i) * e2t[col].to_numpy()[o]) for i, o in enumerate(order)])
            e2t.loc[e2t.index[order], col + "_holm"] = adj
    e2t.to_csv(out / "E2_significance_vs_best.csv", index=False)
    log(f"E2 tests (reference {best}):\n{e2t.to_string()}")
    summary["best_model_by_march_ap"] = best

    # ---------------------------------------------------------------- E3 drift and staleness
    log("=" * 20 + " E3 drift and feature staleness " + "=" * 20)
    prow = []
    for j, f in enumerate(feats):
        prow.append(dict(feature=f, group=next(g for g, v in G.items() if f in v), psi_feb_to_mar=psi(Xf[:, j], Xm[:, j]),
                         missing_feb=float(np.mean(~np.isfinite(Xf[:, j]))), missing_mar=float(np.mean(~np.isfinite(Xm[:, j])))))
    e3p = pd.DataFrame(prow).sort_values("psi_feb_to_mar", ascending=False)
    e3p.to_csv(out / "E3_feature_psi.csv", index=False)
    srows = []
    for k in ens_m:
        for name, pp in [("features at 2017-02-28 (fresh)", ens_m[k]), ("features at 2017-01-31 (stale)", ens_s[k])]:
            srows.append(dict(model=k, march_features=name, **march_metrics(pp)))
        srows.append(dict(model=k, march_features="February holdout (conformal subset)",
                          **M.prob_metrics(y_feb[idx["conformal"]], ens_f[k][idx["conformal"]], ece_bins)))
    e3s = pd.DataFrame(srows)
    e3s.to_csv(out / "E3_staleness_and_decay.csv", index=False)
    summary["drift"] = dict(prevalence_feb=float(y_feb.mean()), prevalence_mar=float(y_mar.mean()),
                            mar_share_returning=float(ctx.returning.mean()),
                            score_psi_best_model=psi(ens_f[best], ens_m[best]),
                            n_features_psi_gt_0_1=int((e3p.psi_feb_to_mar > 0.1).sum()),
                            n_features_psi_gt_0_25=int((e3p.psi_feb_to_mar > 0.25).sum()))
    log(f"E3 top PSI:\n{e3p.head(15).to_string()}\nE3 staleness:\n{e3s.to_string()}")

    # ---------------------------------------------------------------- E4 conformal variants
    log("=" * 20 + " E4 conformal variants under shift " + "=" * 20)
    pf_raw, pm_raw = ens_f[best], ens_m[best]
    scorer = MD.Scorer(None, {}, None, None)
    scorer.fit_platt(pf_raw[idx["calib"]], y_feb[idx["calib"]])
    pf, pm = scorer.platt(pf_raw), scorer.platt(pm_raw)
    cf = idx["conformal"]
    p_cf, y_cf = pf[cf], y_feb[cf]
    alpha = cfg["conformal_alpha"]
    pi_src = float(y_feb[idx["calib"]].mean())
    pi_tgt = em_prior(pm, pi_src)
    log(f"label-shift EM: source churn rate {pi_src:.4f}, estimated March rate {pi_tgt:.4f}, true March rate {y_mar.mean():.4f}")
    variants = {}
    c = MD.fit_conformal(p_cf, y_cf, alpha)
    variants["marginal"] = MD.abstain_conformal(pm, c, "marginal")
    variants["label_mondrian"] = MD.abstain_conformal(pm, c, "mondrian")
    # label-shift weighted (Podkopaev & Ramdas 2021 style): weights w(y) = pi_tgt(y)/pi_src(y) on calibration points
    w_cal = np.where(y_cf == 1, pi_tgt / pi_src, (1 - pi_tgt) / (1 - pi_src))
    s_true = np.where(y_cf == 1, 1 - p_cf, p_cf)
    # for a binary test point the weight depends on the hypothesised label; include class y if score <= q(y)
    q1 = weighted_qhat(s_true, w_cal, pi_tgt / pi_src, alpha)
    q0 = weighted_qhat(s_true, w_cal, (1 - pi_tgt) / (1 - pi_src), alpha)
    inc1, inc0 = (1 - pm) <= q1, pm <= q0
    variants["label_shift_weighted"] = (inc0 ^ inc1, inc1 & ~inc0, inc0, inc1)
    # prior-adjusted probabilities + label-Mondrian
    pm_adj = prior_adjust(pm, pi_src, pi_tgt)
    variants["prior_adjusted_label_mondrian"] = MD.abstain_conformal(pm_adj, c, "mondrian")
    rows = []
    cost_grid = [(c_fn, 1.0, c_a) for c_fn in (5.0, 10.0, 20.0) for c_a in (0.5, 1.0)]
    for name, (dec, yh, i0, i1) in variants.items():
        for g, msk in [("all", np.ones(len(y_mar), bool)), ("returning_ids", ctx.returning), ("unseen_ids", ~ctx.returning)]:
            r = dict(variant=name, subgroup=g, **M.abstention_metrics(y_mar[msk], dec[msk], yh[msk].astype(int), i0[msk], i1[msk]))
            for c_fn, c_fp, c_a in cost_grid:
                r[f"cost_fn{c_fn:g}_fp{c_fp:g}_abs{c_a:g}"] = cost_of(y_mar[msk], dec[msk], yh[msk].astype(int), c_fn, c_fp, c_a)
            rows.append(r)
    # matched-coverage confidence baselines for each variant
    for name, (dec, yh, i0, i1) in list(variants.items()):
        tau = MD.matched_confidence_tau(p_cf, float(MD.abstain_conformal(p_cf, c, "marginal" if name == "marginal" else "mondrian")[0].mean()))
        d2, y2 = MD.abstain_confidence(pm, tau)
        r = dict(variant=f"confidence_matched_to_{name}", subgroup="all", **M.abstention_metrics(y_mar, d2, y2.astype(int)))
        for c_fn, c_fp, c_a in cost_grid:
            r[f"cost_fn{c_fn:g}_fp{c_fp:g}_abs{c_a:g}"] = cost_of(y_mar, d2, y2.astype(int), c_fn, c_fp, c_a)
        rows.append(r)
    for t_name, thr in [("no_abstention@0.5", 0.5)]:
        d2 = np.ones(len(y_mar), bool); y2 = (pm >= thr).astype(int)
        r = dict(variant=t_name, subgroup="all", **M.abstention_metrics(y_mar, d2, y2))
        for c_fn, c_fp, c_a in cost_grid:
            r[f"cost_fn{c_fn:g}_fp{c_fp:g}_abs{c_a:g}"] = cost_of(y_mar, d2, y2, c_fn, c_fp, c_a)
        rows.append(r)
    variants_e4 = dict(variants)
    e4 = pd.DataFrame(rows)
    e4.to_csv(out / "E4_conformal_variants.csv", index=False)
    summary["label_shift"] = dict(pi_src=pi_src, pi_tgt_em=pi_tgt, pi_tgt_true=float(y_mar.mean()))
    log(f"E4:\n{e4[['variant', 'subgroup', 'prediction_set_coverage', 'singleton_decision_coverage', 'selective_risk', 'churn_recall_all_churners']].to_string()}")
    ctx.calibrated = dict(pf=pf, pm=pm, best=best)

    # ---------------------------------------------------------------- E5 SHAP
    log("=" * 20 + " E5 SHAP (LightGBM, seed 11) " + "=" * 20)
    try:
        import shap
        rs = np.random.default_rng(0).choice(len(y_mar), min(50000, len(y_mar)), replace=False)
        sv = shap.TreeExplainer(ctx.lgb_model.raw).shap_values(Xm[rs])
        sv = sv[1] if isinstance(sv, list) else sv
        imp = pd.DataFrame(dict(feature=feats, mean_abs_shap=np.abs(sv).mean(0),
                                group=[next(g for g, v in G.items() if f in v) for f in feats])).sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(out / "E5_shap_importance.csv", index=False)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        shap.summary_plot(sv, Xm[rs], feature_names=feats, show=False, max_display=20)
        plt.tight_layout(); plt.savefig(out / "E5_shap_summary.png", dpi=150); plt.close()
        log(f"E5 top features:\n{imp.head(20).to_string()}")
    except Exception as e:  # noqa: BLE001
        log(f"SHAP failed: {e}")

    # ---------------------------------------------------------------- E6 SAGA (proposed method)
    log("=" * 20 + " E6 SAGA: shift-adjusted group-conditional abstention " + "=" * 20)
    from . import saga as SG
    g_feb = SG.group_of(feb["days_since_first_txn"].cast(pl.Float64).to_numpy())
    g_mar = SG.group_of(mar["days_since_first_txn"].cast(pl.Float64).to_numpy())
    grp_tab = pd.crosstab(pd.Series(np.where(g_mar == 1, "new", "established"), name="saga_group"),
                          pd.Series(np.where(ctx.returning, "returning", "unseen"), name="march_id"))
    grp_tab.to_csv(out / "E6_group_vs_returning.csv")
    log(f"SAGA groups vs returning/unseen (March):\n{grp_tab}")
    true_pi = {k: float(y_mar[g_mar == k].mean()) for k in (0, 1)}
    rows, desc = [], []
    for c_fn, c_abs in [(5.0, 0.5), (10.0, 0.5), (20.0, 0.5), (10.0, 1.0), (20.0, 1.0)]:
        variants = {
            "SAGA (full)": SG.SAGA(True, True, True, c_fn, 1.0, c_abs),
            "SAGA w/o groups": SG.SAGA(False, True, True, c_fn, 1.0, c_abs),
            "SAGA w/o prior shift": SG.SAGA(True, False, True, c_fn, 1.0, c_abs),
            "SAGA w/o cost-aware levels (alpha 0.1/0.1)": SG.SAGA(True, True, False, c_fn, 1.0, c_abs),
            "label Mondrian, cost-aware levels, no groups, no shift": SG.SAGA(False, False, True, c_fn, 1.0, c_abs),
        }
        for name, sg in variants.items():
            sg.fit(pf_raw, y_feb, g_feb, idx["calib"], idx["conformal"], idx["thresh"], pm_raw, g_mar)
            r = sg.predict(pm_raw, g_mar)
            d = sg.describe()
            desc.append(dict(variant=name, c_fn=c_fn, c_abs=c_abs, **{k: json.dumps(v) for k, v in d.items()}))
            for sgn, msk in [("all", np.ones(len(y_mar), bool)), ("returning_ids", ctx.returning), ("unseen_ids", ~ctx.returning),
                             ("saga_group_established", g_mar == 0), ("saga_group_new", g_mar == 1)]:
                met = M.abstention_metrics(y_mar[msk], r["decided"][msk], r["yhat"][msk].astype(int), r["inc0"][msk], r["inc1"][msk])
                rows.append(dict(variant=name, c_fn=c_fn, c_fp=1.0, c_abs=c_abs, subgroup=sgn, alpha0=sg.alphas_[0], alpha1=sg.alphas_[1],
                                 march_cost=cost_of(y_mar[msk], r["decided"][msk], r["yhat"][msk].astype(int), c_fn, 1.0, c_abs),
                                 **met, **({f"cell_cov_{k}": v for k, v in SG.cell_coverage(y_mar, sg._g(g_mar), r["inc0"], r["inc1"]).items()}
                                           if sgn == "all" else {})))
        # baselines at the same costs (from E4, global Platt)
        for name, (dec, yh, i0, i1) in variants_e4.items():
            met = M.abstention_metrics(y_mar, dec, yh.astype(int), i0, i1)
            rows.append(dict(variant=f"baseline: {name}", c_fn=c_fn, c_fp=1.0, c_abs=c_abs, subgroup="all",
                             march_cost=cost_of(y_mar, dec, yh.astype(int), c_fn, 1.0, c_abs), **met))
        # cost-optimal plain threshold on calibrated scores (no abstention), selected on Feb thresh subset
        ths = np.linspace(0.01, 0.99, 99)
        th_sel = idx["thresh"]
        ests = [cost_of(y_feb[th_sel], np.ones(len(th_sel), bool), (pf[th_sel] >= t).astype(int), c_fn, 1.0, c_abs) for t in ths]
        t_best = float(ths[int(np.argmin(ests))])
        yh = (pm >= t_best).astype(int)
        rows.append(dict(variant=f"baseline: cost-optimal threshold {t_best:.2f}, no abstention", c_fn=c_fn, c_fp=1.0, c_abs=c_abs,
                         subgroup="all", march_cost=cost_of(y_mar, np.ones(len(y_mar), bool), yh, c_fn, 1.0, c_abs),
                         **M.abstention_metrics(y_mar, np.ones(len(y_mar), bool), yh)))
    e6 = pd.DataFrame(rows)
    e6.to_csv(out / "E6_saga_results.csv", index=False)
    pd.DataFrame(desc).to_csv(out / "E6_saga_fitted.csv", index=False)
    main = e6[(e6.subgroup == "all")][["variant", "c_fn", "c_abs", "march_cost", "singleton_decision_coverage", "selective_risk",
                                       "churn_recall_all_churners", "prediction_set_coverage"]]
    log(f"E6 (all March IDs):\n{main.to_string()}")
    # prior estimation accuracy and probability quality of group-wise shift-adjusted probabilities
    sg = SG.SAGA(True, True, True).fit(pf_raw, y_feb, g_feb, idx["calib"], idx["conformal"], idx["thresh"], pm_raw, g_mar)
    p_adj = sg.predict(pm_raw, g_mar)["p_adj"]
    sg_np = SG.SAGA(True, False, True).fit(pf_raw, y_feb, g_feb, idx["calib"], idx["conformal"], idx["thresh"], pm_raw, g_mar)
    p_grp = sg_np.predict(pm_raw, g_mar)["p_adj"]
    pr = [dict(probabilities="global Platt (February)", **march_metrics(pm)),
          dict(probabilities="group-wise Platt (February)", **march_metrics(p_grp)),
          dict(probabilities="group-wise Platt + EM prior shift (SAGA)", **march_metrics(p_adj)),
          dict(probabilities="global Platt + global EM prior shift", **march_metrics(prior_adjust(pm, pi_src, pi_tgt)))]
    for k in (0, 1):
        pr.append(dict(probabilities=f"prior estimate group {k}", pi_src=sg.pi_src_[k], pi_tgt_em=sg.pi_tgt_[k], pi_tgt_true=true_pi[k],
                       share_src=sg.share_src_[k], share_tgt=sg.share_tgt_[k]))
    e6p = pd.DataFrame(pr)
    e6p.to_csv(out / "E6_saga_probabilities_and_priors.csv", index=False)
    log(f"E6 probabilities/priors:\n{e6p.to_string()}")
    summary["saga"] = dict(groups="1 = first transaction < 60 days before cutoff or none; 0 = established",
                           pi_tgt_em={str(k): sg.pi_tgt_[k] for k in (0, 1)}, pi_tgt_true={str(k): true_pi[k] for k in (0, 1)})

    summary["written_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (out / "study_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    ctx.summary = summary
    return ctx
