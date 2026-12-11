"""Exp 1: efficiency of each learner (selected hyperparameters, seed 11, refit on the Feb dev subset), the decision
layer (Chow, CAC) and snapshot construction.

Memory: process RSS sampled every 50 ms with psutil (peak, and peak minus the RSS before the step, which already
holds the feature matrices); GPU: torch.cuda.max_memory_allocated. Latency: batch scoring of the full March cohort,
median of 5 repeats, reported per 1,000 subscribers (CPU for LR/trees, GPU for the FT-Transformer).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V  # noqa: E402

OUT = V.OUT / "1_efficiency"


def model_size(name, m):
    raw = m.raw
    if name == "logreg":
        clf = raw.named_steps["clf"]
        return dict(n_parameters=int(clf.coef_.size + clf.intercept_.size), n_inputs_after_encoding=int(clf.coef_.shape[1]),
                    size_note="coefficients + intercept after winsorise/impute(+indicators)/one-hot")
    if name == "lightgbm":
        dm = raw.dump_model(num_iteration=m.best_iter)
        trees = dm["tree_info"]
        leaves = sum(t["num_leaves"] for t in trees)
        return dict(n_trees=len(trees), total_leaves=int(leaves), total_nodes=int(2 * leaves - len(trees)))
    if name == "xgboost":
        b = raw.get_booster()
        df = b.trees_to_dataframe()
        df = df[df.Tree <= m.best_iter]
        return dict(n_trees=int(df.Tree.nunique()), total_leaves=int((df.Feature == "Leaf").sum()), total_nodes=int(len(df)))
    if name == "catboost":
        lc = raw.get_tree_leaf_counts()
        return dict(n_trees=int(raw.tree_count_), total_leaves=int(np.sum(lc)), total_nodes=int(2 * np.sum(lc) - raw.tree_count_),
                    size_note="oblivious trees; model uses best iteration (use_best_model=True)")
    if name == "ft_transformer":
        mod = raw.model_
        return dict(n_parameters=int(sum(p.numel() for p in mod.parameters() if p.requires_grad)))
    return {}


def ftt_flops(raw, n_feat_num, n_cat, prm):
    """Analytic forward FLOPs per subscriber (1 multiply-add = 2 FLOPs), plus torch FlopCounterMode on a batch."""
    d, L = prm["d"], prm["n_blocks"]
    T = 1 + n_feat_num + n_cat              # CLS + numeric tokens + categorical tokens
    ffn = int(d * 4 / 3)
    tok = 3 * n_feat_num * d                # x*w + b + miss*m (elementwise)
    per_block = (2 * T * d * 3 * d          # Q,K,V projections
                 + 2 * T * T * d * 2        # QK^T and attn*V
                 + 2 * T * d * d            # output projection
                 + 2 * T * d * ffn * 2)     # FFN two linears
    head = 2 * d
    analytic = tok + L * per_block + head
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    mod = raw.model_
    mod.eval()
    nb = 1000
    xn = torch.zeros(nb, n_feat_num, device=raw.dev_)
    xm = torch.zeros(nb, n_feat_num, device=raw.dev_)
    xc = torch.zeros(nb, n_cat, dtype=torch.long, device=raw.dev_)
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
        mod(xn, xm, xc)
    return dict(tokens_per_subscriber=T, ftt_flops_analytic_per_subscriber=int(analytic),
                ftt_flops_torch_counter_per_subscriber=float(fc.get_total_flops() / nb),
                flops_note="analytic: matmuls of attention/FFN + tokenizer + head (softmax, LayerNorm, GELU excluded); "
                           "torch.utils.flop_counter counts matmul/linear FLOPs only (2 FLOPs per MAC)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = V.Logger(OUT / "log.txt")
    hw = V.hardware()
    import subprocess
    try:
        hw["gpu_processes_during_run"] = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    log(f"hardware: {json.dumps(hw)}")
    d = V.load_data()
    from kkchurn.study import FITTERS
    import torch
    feats, cat = list(d["feats"]), list(d["cat"])
    Xf, Xm, y = d["Xf"], d["Xm"], d["y_feb"]
    tr, va = d["dev_tr"], d["dev_va"]
    params = V.tuned_params()
    rows = []
    for name in ["logreg", "lightgbm", "xgboost", "catboost", "ft_transformer"]:
        log(f"--- {name}: fit seed 11 on dev ({len(tr):,} train / {len(va):,} early-stopping rows)")
        gpu = name == "ft_transformer"
        if gpu:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        with V.RSSSampler() as rs:
            m = FITTERS[name](Xf[tr], y[tr], Xf[va], y[va], feats, cat, params[name], 11)
        r = dict(learner=name, fit_seconds=rs.seconds, fit_peak_rss_gb=rs.peak_gb, fit_rss_increase_gb=rs.delta_gb,
                 best_iteration=m.best_iter)
        if gpu:
            r["fit_gpu_max_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
        r.update(model_size(name, m))
        if gpu:
            r.update(ftt_flops(m.raw, len(m.raw.pre_.num_idx), len(m.raw.pre_.cat_idx), params[name]))
        # scoring: memory on one pass, then latency median of 5
        m.predict(Xm[:2000])  # warm-up
        if gpu:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with V.RSSSampler() as rs2:
            p = m.predict(Xm)
        r.update(score_peak_rss_gb=rs2.peak_gb, score_rss_increase_gb=rs2.delta_gb)
        if gpu:
            r["score_gpu_max_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
        ts = []
        for _ in range(5):
            if gpu:
                torch.cuda.synchronize()
            t0 = time.perf_counter(); m.predict(Xm)
            if gpu:
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        med = float(np.median(ts))
        z = np.load(V.STUDY / "cache" / f"{name}_seed11.npz")
        from sklearn.metrics import average_precision_score
        r.update(score_device="GPU (" + str(hw.get("gpu")) + ")" if gpu else "CPU", n_scored=len(Xm),
                 score_seconds_median=med, score_seconds_all=json.dumps([round(t, 3) for t in ts]),
                 ms_per_1000_subscribers=1000 * med / len(Xm) * 1000,
                 march_ap_refit=float(average_precision_score(d["y_mar"], p)),
                 march_ap_study_cache=float(average_precision_score(d["y_mar"], z["pm"])),
                 max_abs_diff_vs_study_cache=float(np.abs(p - z["pm"]).max()),
                 note="FT-Transformer scoring includes CPU quantile preprocessing" if gpu else "")
        rows.append(r)
        log(json.dumps(r, default=str))
        pd.DataFrame(rows).to_csv(OUT / "efficiency_learners.csv", index=False)
        del m
    # ---------------- decision layer (seed-averaged XGBoost scores of the study, as in E8a)
    from run_paper_exps import chow, saga_fit
    idx = V.idx_of(d)
    yf, g_feb, g_mar = d["y_feb"], d["g_feb"], d["g_mar"]
    zs = [np.load(V.STUDY / "cache" / f"xgboost_seed{s}.npz") for s in V.SEEDS]
    pf_raw, pm_raw = np.mean([z["pf"] for z in zs], 0), np.mean([z["pm"] for z in zs], 0)
    drow = []
    for c_fn, c_abs in [(10.0, 0.5), (20.0, 1.0)]:
        tf, ta, tcf, tca = [], [], [], []
        for _ in range(5):
            t0 = time.perf_counter(); sc = V.platt_fit(pf_raw[idx["calib"]], yf[idx["calib"]]); tf.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); pm = sc.platt(pm_raw); chow(pm, c_fn, c_abs); ta.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            sg = saga_fit(pf_raw, yf, g_feb, idx["calib"], idx["conformal"], idx["thresh"], pm_raw, g_mar, c_fn, c_abs)
            tcf.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); sg.predict(pm_raw, g_mar); tca.append(time.perf_counter() - t0)
        for rule, f, a in [("Chow (Platt fit on calib; apply = Platt + cost rule)", tf, ta),
                           ("CAC (Platt + Mondrian quantiles for 17 alphas + 17x17 level grid and 199 thresholds on selection subset)", tcf, tca)]:
            drow.append(dict(rule=rule, c_fn=c_fn, c_abs=c_abs, fit_seconds_median=float(np.median(f)),
                             apply_seconds_median_march=float(np.median(a)),
                             apply_ms_per_1000=1000 * float(np.median(a)) / len(pm_raw) * 1000, n_fit_rows=len(idx["calib"]) + len(idx["conformal"]) + len(idx["thresh"]),
                             n_apply=len(pm_raw)))
    pd.DataFrame(drow).to_csv(OUT / "efficiency_decision_layer.csv", index=False)
    log(pd.DataFrame(drow).to_string())
    # ---------------- snapshot construction for one cutoff (2017-02-28) into a scratch folder
    from kkchurn.features import build_snapshot
    from kkchurn import userlogs as UL
    import datetime as dt
    cut = dt.date(2017, 2, 28)
    scratch = V.ROOT / "work" / "features" / "v5_extra_timing"
    scratch.mkdir(parents=True, exist_ok=True)
    srows = []
    with V.RSSSampler() as rs:
        build_snapshot(cut, V.ROOT / "work" / "buckets" / "study_full", 32, False, scratch)
    srows.append(dict(step="transaction snapshot (35 features, 32 Parquet buckets, all 2.36M customers with history)",
                      seconds=rs.seconds, peak_rss_gb=rs.peak_gb, rss_increase_gb=rs.delta_gb))
    with V.RSSSampler() as rs:
        UL.build_log_snapshot(cut, V.ROOT / "work" / "buckets" / "study_full" / "user_logs", 32, scratch / f"user_logs_{cut}.parquet")
    srows.append(dict(step="user_logs snapshot (23 features, 180-day window, pre-filtered buckets)",
                      seconds=rs.seconds, peak_rss_gb=rs.peak_gb, rss_increase_gb=rs.delta_gb))
    sn = pd.DataFrame(srows)
    sn["note"] = "excludes one-off CSV->Parquet bucketing (reused); members features not timed separately"
    sn.to_csv(OUT / "efficiency_snapshot.csv", index=False)
    log(sn.to_string())
    (OUT / "hardware.json").write_text(json.dumps(hw, indent=2))
    log("done")


if __name__ == "__main__":
    main()
