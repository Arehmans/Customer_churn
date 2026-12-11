"""End-to-end run: preflight -> Parquet buckets -> snapshots -> February fitting/freezing -> March evaluation -> exports."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl

from . import metrics as M
from . import modeling as MD
from . import plots
from .config import Paths
from .features import build_cohort, build_snapshot, id_in, month_overlap
from .logutil import elapsed, log, set_log_file
from .preflight import OPTIONAL, read_and_check_labels, resolve_sources
from .transactions import Hasher, convert_transactions, decide_v2

NOTES = [
    "Labels are the official train.csv (Feb) / train_v2.csv (Mar); no reconstructed labels are used.",
    "February->March is a retrospective out-of-time benchmark; March shares customers with February and is not "
    "an independent dataset. Results are reported separately for returning and unseen IDs.",
    "February churn outcomes may still be maturing at the 2017-02-28 cutoff; nothing here shows these labels would "
    "have been available for prospective deployment.",
    "Conformal coverage on March is reported empirically; exchangeability does not hold across months, so no "
    "conformal guarantee is claimed.",
    "Bootstrap intervals quantify sampling uncertainty within March only, not robustness across months.",
]
PROB_COLS = ["n", "prevalence", "average_precision", "roc_auc", "log_loss", "brier", "ece"]
DEC_COLS = ["precision", "recall", "f1", "tp", "fp", "fn", "tn"]
ABS_COLS = ["prediction_set_coverage", "singleton_decision_coverage", "selective_risk", "decided_precision",
            "churn_recall_all_churners", "churner_abstention_rate", "empty_set_rate", "two_class_set_rate"]
CAT_FEATURES = ["last_payment_method_id"]


def _versions():
    import lightgbm, pyarrow, sklearn
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "polars": pl.__version__, "pyarrow": pyarrow.__version__,
            "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__}


def stage(name):
    log("=" * 20 + f" {name} " + "=" * 20)


def run(cfg: dict) -> SimpleNamespace:
    P = Paths(cfg)
    P.make()
    set_log_file(P.out_dir / "run_log.txt")
    ctx = SimpleNamespace(cfg=cfg, paths=P, status="in_progress", versions=_versions())
    log(f"run '{cfg['run_name']}' mode={cfg['run_mode']} source={cfg['data_source']} out={P.out_dir}")
    log(f"versions: {ctx.versions}")
    try:
        _run(ctx)
        ctx.status = "completed"
    except Exception as e:
        ctx.status = "failed"
        ctx.error = f"{type(e).__name__}: {e}"
        log("FAILED: " + ctx.error)
        log(traceback.format_exc())
        write_run_config(ctx)
        raise
    write_run_config(ctx)
    from .report import write_report
    write_report(ctx)
    scope = {"fixture": "SYNTHETIC FIXTURE: numbers test the code path only and are not results.",
             "kaggle": ("SMOKE RUN on a hash-sampled subset of customers: not the full benchmark."
                        if cfg["run_mode"] == "smoke" else "FULL-DATA RUN on all official February and March IDs.")}
    log(f"run finished in {elapsed():.0f}s. {scope[cfg['data_source']]}")
    return ctx


def write_run_config(ctx):
    c = ctx
    rc = dict(status=c.status, error=getattr(c, "error", None),
              written_at=dt.datetime.now(dt.timezone.utc).isoformat(), run_name=c.cfg["run_name"],
              config=c.cfg, paths=c.paths.as_dict(), versions=c.versions,
              dataset_root=str(getattr(c, "dataset_root", None)), discovery_report=getattr(c, "discovery_report", None),
              sources=getattr(c, "sources", None), transactions_v2_decision=getattr(c, "v2", None),
              cutoffs=dict(feb=c.cfg["feb_cutoff"], mar=c.cfg["mar_cutoff"]),
              feature_snapshots=getattr(c, "snap_info", None), features=getattr(c, "features", None),
              categorical_features=CAT_FEATURES, cohort_overlap=getattr(c, "overlap", None),
              split_sizes=getattr(c, "split_sizes", None), frozen_choices=getattr(c, "frozen", None),
              frozen_digest=getattr(c, "frozen_digest", None), self_tests=getattr(c, "self_test_summary", None),
              runtime_seconds=round(elapsed(), 1), notes=NOTES)
    if c.status == "completed":
        rc["output_files"] = sorted(str(p.relative_to(c.paths.out_dir)) for p in c.paths.out_dir.rglob("*") if p.is_file())
    (c.paths.out_dir / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))


def _run(ctx):
    cfg, P = ctx.cfg, ctx.paths
    feb_cut = dt.date.fromisoformat(cfg["feb_cutoff"])
    mar_cut = dt.date.fromisoformat(cfg["mar_cutoff"])
    frac = cfg["smoke_sample_fraction"] if cfg["run_mode"] == "smoke" else 1.0
    hasher = Hasher(frac, cfg["sample_hash_seed"], cfg["n_buckets"], cfg["bucket_hash_seed"])
    ctx.hasher, ctx.feb_cut, ctx.mar_cut = hasher, feb_cut, mar_cut

    # ------------------------------------------------------------ S01 preflight
    stage("S01 data preflight")
    ctx.dataset_root, ctx.sources, ctx.discovery_report = resolve_sources(
        P.input_root, P.excluded_roots(), P.extract_dir, cfg.get("dataset_root_override"))

    def load_labels(name):
        path = ctx.sources[name]["csv_path"]
        df = read_and_check_labels(path)
        n_raw, prev_all = df.height, float(df["is_churn"].mean())
        df = df.filter(pl.Series(hasher.sample_mask(df["msno"]))).sort("msno")
        log(f"{name}: path={path} rows={n_raw:,} unique_ids={n_raw:,} prevalence={prev_all:.4f} | used in this run: "
            f"{df.height:,} rows (sample fraction {frac}), prevalence={df['is_churn'].mean():.4f}")
        ctx.sources[name].update(rows_total=n_raw, unique_ids=n_raw, prevalence_total=prev_all, rows_used=df.height,
                                 prevalence_used=float(df["is_churn"].mean()))
        return df

    feb_labels = load_labels("train.csv")
    mar_labels = load_labels("train_v2.csv")

    # ------------------------------------------------------------ S02 transactions
    stage("S02 transactions -> Parquet buckets, date coverage, transactions_v2 decision")
    ctx.tx_stats = {}
    for name in ["transactions.csv"] + [n for n in OPTIONAL if n in ctx.sources]:
        log(f"converting {name} ...")
        s = convert_transactions(ctx.sources[name], P.bucket_dir / name.replace(".csv", ""), hasher,
                                 cfg["csv_block_bytes"])
        ctx.tx_stats[name] = s
        ctx.sources[name].update(s)
        log(f"{name}: rows_read={s['rows_read']:,} rows_kept={s['rows_kept']:,} transaction_date "
            f"{s['min_txn_date']}..{s['max_txn_date']} (unparsable: {s['n_bad_txn_date']}) "
            f"membership_expire_date {s['min_expire_date']}..{s['max_expire_date']}")
    ctx.v2 = decide_v2(ctx.tx_stats, feb_cut, mar_cut, cfg["use_transactions_v2"], P.bucket_dir, cfg["n_buckets"])
    ctx.use_v2 = ctx.v2["use_transactions_v2"]
    log(f"transactions_v2 decision: {json.dumps(ctx.v2, default=str)}")

    # ------------------------------------------------------------ S03 snapshots + cohorts
    stage("S03 feature snapshots and official-label cohorts")
    ctx.snap_paths, ctx.snap_info = {}, {}
    for tag, cut in [("feb", feb_cut), ("mar", mar_cut)]:
        path, latest = build_snapshot(cut, P.bucket_dir, cfg["n_buckets"], ctx.use_v2, P.feat_dir)
        ctx.snap_paths[tag] = path
        ctx.snap_info[tag] = dict(path=str(path), cutoff=str(cut), latest_transaction_used=latest)
    feb = build_cohort(feb_labels, ctx.snap_paths["feb"], "February")
    mar = build_cohort(mar_labels, ctx.snap_paths["mar"], "March")
    mar = id_in(mar, feb, "returning_id")
    ctx.feb_labels, ctx.mar_labels, ctx.feb, ctx.mar = feb_labels, mar_labels, feb, mar
    features = [c for c in feb.columns if c not in ("msno", "is_churn")]
    assert "msno" not in features and "returning_id" not in features
    assert features == [c for c in mar.columns if c not in ("msno", "is_churn", "returning_id")]
    ctx.features = features
    ctx.overlap = month_overlap(feb, mar)
    log(f"customer overlap: {json.dumps(ctx.overlap)}")
    pd.DataFrame([ctx.overlap]).to_csv(P.out_dir / "cohort_overlap.csv", index=False)
    log("Note: March shares customers with February; it is an out-of-time evaluation month, not an independent dataset.")

    def to_X(df):
        return df.select([pl.col(c).cast(pl.Float64) for c in features]).to_numpy()

    # ------------------------------------------------------------ S04 February fitting, then freeze
    stage("S04 February splits, model fitting, calibration, thresholds, conformal; freeze")
    X_feb, y_feb = to_X(feb), feb["is_churn"].to_numpy().astype(int)
    idx, dev_tr, dev_va = MD.february_splits(y_feb, cfg["split_fractions"], cfg["master_seed"],
                                             cfg["lgb_inner_valid_frac"])
    ctx.idx, ctx.dev_tr, ctx.dev_va, ctx.y_feb = idx, dev_tr, dev_va, y_feb
    ctx.split_sizes = {k: dict(n=int(len(v)), churners=int(y_feb[v].sum()), prevalence=float(y_feb[v].mean()))
                       for k, v in idx.items()}
    ctx.split_sizes["dev_inner_train"] = dict(n=int(len(dev_tr)), churners=int(y_feb[dev_tr].sum()))
    ctx.split_sizes["dev_inner_valid"] = dict(n=int(len(dev_va)), churners=int(y_feb[dev_va].sum()))
    log(f"February splits: {json.dumps(ctx.split_sizes)}")
    write_run_config(ctx)

    log("fitting logistic regression on dev ...")
    lr = MD.make_logreg(features, CAT_FEATURES, cfg["lr_C"]).fit(X_feb[idx["dev"]], y_feb[idx["dev"]])
    boosters = {}
    for s in cfg["ensemble_seeds"]:
        boosters[s] = MD.train_lgb(X_feb, y_feb, dev_tr, dev_va, features, CAT_FEATURES, cfg["lgb_params"], s,
                                   cfg["lgb_max_rounds"], cfg["lgb_early_stopping"], cfg["lgb_num_threads"])
        log(f"LightGBM seed {s}: best_iteration={boosters[s].best_iteration}")
    single_seed = cfg["ensemble_seeds"][0]
    scorer = MD.Scorer(lr, boosters, single_seed, float(y_feb[idx["dev"]].mean()))
    S_feb = scorer.score(X_feb)
    scorer.fit_platt(S_feb["lgb_ensemble_raw"][idx["calib"]], y_feb[idx["calib"]])
    S_feb["lgb_ensemble_platt"] = scorer.platt(S_feb["lgb_ensemble_raw"])

    th = idx["thresh"]
    thresholds = {}
    for m in ["logreg", "lgb_single", "lgb_ensemble_raw", "lgb_ensemble_platt"]:
        t, f = MD.f1_opt_threshold(y_feb[th], S_feb[m][th])
        thresholds[m] = dict(threshold=t, feb_thresh_subset_f1=f)

    cf = idx["conformal"]
    p_cf, y_cf = S_feb["lgb_ensemble_platt"][cf], y_feb[cf]
    alpha = cfg["conformal_alpha"]
    conformal = {a: MD.fit_conformal(p_cf, y_cf, a) for a in sorted(set(cfg["alpha_grid"] + [alpha]))}
    tau = {}
    for kind in ("marginal", "mondrian"):
        dec, _, _, _ = MD.abstain_conformal(p_cf, conformal[alpha], kind)
        target = float(dec.mean())
        t = MD.matched_confidence_tau(p_cf, target)
        tau[kind] = dict(feb_singleton_coverage_target=target, tau=t,
                         feb_confidence_decision_coverage=float(np.mean(np.maximum(p_cf, 1 - p_cf) >= t)))
    MD.log_choices(thresholds, conformal[alpha], tau)

    for s, b in boosters.items():
        b.save_model(str(P.model_dir / f"lgb_seed{s}.txt"), num_iteration=b.best_iteration)
    frozen = dict(frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(), feb_prevalence_dev=scorer.prevalence,
                  single_lgb_seed=single_seed, ensemble_seeds=cfg["ensemble_seeds"],
                  lgb_best_iterations={str(s): b.best_iteration for s, b in boosters.items()},
                  logreg_C=cfg["lr_C"], platt=dict(a=scorer.platt_a, b=scorer.platt_b), thresholds=thresholds,
                  conformal={str(k): v for k, v in conformal.items()}, conformal_alpha_main=alpha,
                  confidence_tau=tau)
    (P.out_dir / "frozen_choices.json").write_text(json.dumps(frozen, indent=2))
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    ctx.frozen, ctx.frozen_digest = frozen, digest
    log(f"all February choices frozen -> {P.out_dir / 'frozen_choices.json'} (sha256 {digest[:12]})")
    ctx.scorer, ctx.thresholds, ctx.conformal, ctx.tau, ctx.alpha = scorer, thresholds, conformal, tau, alpha

    # ------------------------------------------------------------ S05 March scoring
    stage("S05 March scoring with frozen choices; metrics")
    assert hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest() == digest
    assert json.loads((P.out_dir / "frozen_choices.json").read_text()) == frozen
    X_mar, y_mar = to_X(mar), mar["is_churn"].to_numpy().astype(int)
    S_mar = scorer.score(X_mar)
    returning = mar["returning_id"].to_numpy().astype(bool)
    has_hist = mar["has_txn_history"].to_numpy().astype(bool)
    groups = {"all": np.ones(len(y_mar), bool), "returning_ids": returning, "unseen_ids": ~returning,
              "with_txn_history": has_hist, "no_txn_history": ~has_hist}
    ctx.S_feb, ctx.S_mar, ctx.y_mar, ctx.groups = S_feb, S_mar, y_mar, groups

    prob_models = ["baseline_prevalence", "logreg", "lgb_single", "lgb_ensemble_raw", "lgb_ensemble_platt"]
    decision_rules = {"baseline_prevalence@0.5": ("baseline_prevalence", 0.5)}
    for m in ["logreg", "lgb_single", "lgb_ensemble_raw", "lgb_ensemble_platt"]:
        decision_rules[f"{m}@0.5"] = (m, 0.5)
        decision_rules[f"{m}@feb_tuned"] = (m, thresholds[m]["threshold"])

    def abstention_rules(p):
        rules = {}
        for kind in ("marginal", "mondrian"):
            dec, yh, i0, i1 = MD.abstain_conformal(p, conformal[alpha], kind)
            rules[f"conformal_{kind}_alpha{alpha}"] = (dec, yh, i0, i1)
            dec2, yh2 = MD.abstain_confidence(p, tau[kind]["tau"])
            rules[f"confidence_matched_to_{kind}"] = (dec2, yh2, None, None)
        rules["no_abstention@0.5"] = (np.ones(len(p), bool), p >= 0.5, None, None)
        rules["no_abstention@feb_tuned"] = (np.ones(len(p), bool), p >= thresholds["lgb_ensemble_platt"]["threshold"],
                                            None, None)
        return rules

    results = []

    def add(eval_set, subgroup, model, rule, kind, mets):
        for k, v in mets.items():
            results.append(dict(eval_set=eval_set, subgroup=subgroup, model=model, rule=rule, metric_type=kind,
                                metric=k, value=v))

    def evaluate(eval_set, y, S, grps, with_abstention=True):
        for g, msk in grps.items():
            if msk.sum() == 0:
                continue
            for mod in prob_models:
                add(eval_set, g, mod, "probability", "probability", M.prob_metrics(y[msk], S[mod][msk], cfg["ece_bins"]))
            for rule, (mod, t) in decision_rules.items():
                add(eval_set, g, mod, rule, "decision", M.decision_metrics(y[msk], (S[mod][msk] >= t).astype(int)))
            if with_abstention:
                for rule, (dec, yh, i0, i1) in abstention_rules(S["lgb_ensemble_platt"][msk]).items():
                    add(eval_set, g, "lgb_ensemble_platt", rule, "abstention",
                        M.abstention_metrics(y[msk], dec, yh.astype(int), i0, i1))

    # February conformal subset = untouched holdout for probability/decision metrics (abstention rules fitted on it)
    evaluate("feb_conformal_subset_holdout", y_feb[cf], {k: v[cf] for k, v in S_feb.items()},
             {"all": np.ones(len(cf), bool)}, with_abstention=False)
    evaluate("march_out_of_time", y_mar, S_mar, groups)
    res = pd.DataFrame(results)
    res.to_csv(P.out_dir / "results.csv", index=False)
    ctx.res = res

    cm = res[res.metric_type.isin(["decision", "abstention"]) & res.metric.isin(["tp", "fp", "fn", "tn", "fn_decided", "abstained"])]
    cm.pivot_table(index=["eval_set", "subgroup", "model", "rule"], columns="metric", values="value",
                   aggfunc="first").reset_index().to_csv(P.out_dir / "confusion_matrices.csv", index=False)
    res[(res.eval_set == "march_out_of_time") & (res.subgroup != "all")].to_csv(P.out_dir / "march_subgroups.csv",
                                                                                 index=False)
    for kind, cols in [("probability", PROB_COLS), ("decision", DEC_COLS), ("abstention", ABS_COLS)]:
        t = table(res, "march_out_of_time", kind, cols=cols)
        t.to_csv(P.out_dir / f"march_{kind}_table.csv")
        log(f"March {kind} metrics:\n{t.to_string(float_format=lambda v: f'{v:.4f}')}")
    sub = (res[(res.eval_set == "march_out_of_time") & (res.metric_type == "probability") & res.metric.isin(PROB_COLS)]
           .pivot_table(index=["subgroup", "model"], columns="metric", values="value", aggfunc="first", sort=False)[PROB_COLS])
    sub.to_csv(P.out_dir / "march_probability_by_subgroup.csv")
    log(f"March probability metrics by subgroup:\n{sub.to_string(float_format=lambda v: f'{v:.4f}')}")

    def g(model, rule, metric, eval_set="march_out_of_time", subgroup="all"):
        v = res[(res.eval_set == eval_set) & (res.subgroup == subgroup) & (res.model == model) & (res.rule == rule)
                & (res.metric == metric)].value
        return float(v.iloc[0]) if len(v) else np.nan
    ctx.g = g

    abl = []
    ref_f1 = g("lgb_ensemble_raw", "lgb_ensemble_raw@0.5", "f1")
    for name, mod, rule, calibrated, tuned in [
            ("raw ensemble, threshold 0.5", "lgb_ensemble_raw", "lgb_ensemble_raw@0.5", False, False),
            ("raw ensemble, Feb-tuned raw threshold", "lgb_ensemble_raw", "lgb_ensemble_raw@feb_tuned", False, True),
            ("Platt ensemble, threshold 0.5", "lgb_ensemble_platt", "lgb_ensemble_platt@0.5", True, False),
            ("Platt ensemble, Feb-tuned threshold", "lgb_ensemble_platt", "lgb_ensemble_platt@feb_tuned", True, True)]:
        abl.append(dict(ablation="calibration_vs_threshold", variant=name, calibrated=calibrated,
                        feb_tuned_threshold=tuned, threshold=thresholds[mod]["threshold"] if tuned else 0.5,
                        log_loss=g(mod, "probability", "log_loss"), brier=g(mod, "probability", "brier"),
                        ece=g(mod, "probability", "ece"), average_precision=g(mod, "probability", "average_precision"),
                        precision=g(mod, rule, "precision"), recall=g(mod, rule, "recall"), f1=g(mod, rule, "f1"),
                        delta_f1_vs_raw_0p5=g(mod, rule, "f1") - ref_f1))
    for name, mod in [("single LightGBM", "lgb_single"),
                      (f"{len(boosters)}-seed LightGBM ensemble (raw)", "lgb_ensemble_raw"),
                      ("logistic regression", "logreg"), ("February prevalence baseline", "baseline_prevalence")]:
        abl.append(dict(ablation="model_comparison", variant=name,
                        **{k: g(mod, "probability", k) for k in ["average_precision", "roc_auc", "log_loss", "brier", "ece"]},
                        f1_feb_tuned=g(mod, f"{mod}@feb_tuned", "f1") if mod != "baseline_prevalence" else np.nan))
    for rule in abstention_rules(S_mar["lgb_ensemble_platt"][:1]).keys():
        row = dict(ablation="abstention", variant=rule)
        for k in ABS_COLS + ["n_decided"]:
            row[k] = g("lgb_ensemble_platt", rule, k)
        abl.append(row)
    ctx.abl = pd.DataFrame(abl)
    ctx.abl.to_csv(P.out_dir / "ablations.csv", index=False)
    log(f"ablations:\n{ctx.abl.to_string(float_format=lambda v: f'{v:.4f}')}")

    # ------------------------------------------------------------ S06 plots
    stage("S06 plots")
    subtitle = f"March 2017 cohort, features through {mar_cut} - run {cfg['run_name']}"
    if cfg["data_source"] == "fixture":
        subtitle += " (SYNTHETIC FIXTURE)"
    plots.pr_plot(P.out_dir / "pr_curves_march.png", y_mar, S_mar, subtitle)
    plots.calibration_plot(P.out_dir / "calibration_march.png", y_mar, S_mar, groups, cfg["ece_bins"], subtitle)
    frozen_pts = {r: (g("lgb_ensemble_platt", r, "singleton_decision_coverage"), g("lgb_ensemble_platt", r, "selective_risk"))
                  for r in [f"conformal_marginal_alpha{alpha}", "confidence_matched_to_marginal"]}
    plots.risk_coverage_plot(P.out_dir / "risk_coverage_march.png", y_mar, S_mar["lgb_ensemble_platt"], conformal,
                             frozen_pts, subtitle)

    # ------------------------------------------------------------ S07 bootstrap
    stage("S07 paired bootstrap within March")
    from sklearn.metrics import average_precision_score as ap, brier_score_loss as bs, log_loss as ll
    t_raw, t_cal = thresholds["lgb_ensemble_raw"]["threshold"], thresholds["lgb_ensemble_platt"]["threshold"]
    clip = MD.eps_clip
    comparisons = {
        "AP: ensemble - logreg": lambda y, S: ap(y, S["lgb_ensemble_raw"]) - ap(y, S["logreg"]),
        "AP: ensemble - single LightGBM": lambda y, S: ap(y, S["lgb_ensemble_raw"]) - ap(y, S["lgb_single"]),
        "Brier: Platt - raw ensemble": lambda y, S: bs(y, S["lgb_ensemble_platt"]) - bs(y, S["lgb_ensemble_raw"]),
        "Log loss: Platt - raw ensemble": lambda y, S: ll(y, clip(S["lgb_ensemble_platt"]), labels=[0, 1])
        - ll(y, clip(S["lgb_ensemble_raw"]), labels=[0, 1]),
        "F1: Platt@tuned - raw@tuned": lambda y, S: M.f1_at(y, S["lgb_ensemble_platt"], t_cal) - M.f1_at(y, S["lgb_ensemble_raw"], t_raw),
        "F1: Platt@tuned - Platt@0.5": lambda y, S: M.f1_at(y, S["lgb_ensemble_platt"], t_cal) - M.f1_at(y, S["lgb_ensemble_platt"], 0.5),
        "F1: raw@tuned - raw@0.5": lambda y, S: M.f1_at(y, S["lgb_ensemble_raw"], t_raw) - M.f1_at(y, S["lgb_ensemble_raw"], 0.5),
    }
    boot = M.paired_bootstrap(y_mar, S_mar, comparisons, cfg["bootstrap_reps"], cfg["bootstrap_seed"])
    ctx.boot = pd.DataFrame(boot)
    if boot:
        ctx.boot.to_csv(P.out_dir / "bootstrap_march.csv", index=False)
        log(f"bootstrap ({cfg['bootstrap_reps']} reps; within-March sampling uncertainty only):\n"
            f"{ctx.boot.drop(columns='note').to_string(float_format=lambda v: f'{v:.4f}')}")
    else:
        log("bootstrap skipped")

    # ------------------------------------------------------------ S08 self-tests
    stage("S08 self-tests")
    from .selftests import run_self_tests
    tests = run_self_tests(ctx)
    tests.to_csv(P.out_dir / "self_tests.csv", index=False)
    ctx.self_test_summary = dict(passed=int(tests.passed.sum()), total=int(len(tests)))
    if not tests.passed.all():
        raise AssertionError(f"self-tests failed:\n{tests[~tests.passed].to_string()}")


def table(res, eval_set, kind, subgroup="all", cols=None):
    t = res[(res.eval_set == eval_set) & (res.metric_type == kind) & (res.subgroup == subgroup)]
    t = t.pivot_table(index=["model", "rule"], columns="metric", values="value", aggfunc="first", sort=False)
    return t[cols] if cols else t
