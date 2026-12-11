"""Exp 4: hyperparameter sensitivity.

(a) One-at-a-time perturbations around the selected hyperparameters (runs/study_full/E2_tuned_params.json), seed 11,
    fit on the Feb dev subset (same inner early-stopping split), March AP (fresh features) and February holdout AP
    (conformal subset, never used for fitting).
(b) The 12 random-search trials of E2 (6 for LR) re-fitted exactly as in tuning (same sampled params, seed 20170331,
    same dev split), adding March AP and Feb holdout AP next to the inner-validation log loss that was used for
    selection. Shows whether the Feb selection criterion ranks configurations as March AP would.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V  # noqa: E402

OUT = V.OUT / "4_hparam_sensitivity"


def perturbations(params):
    P = []
    lg, xg, cb, ft = params["lightgbm"], params["xgboost"], params["catboost"], params["ft_transformer"]
    P.append(("lightgbm", "selected", "-", lg))
    for k, f in [("learning_rate", 0.5), ("learning_rate", 2.0)]:
        P.append(("lightgbm", k, f"x{f:g}", {**lg, k: lg[k] * f}))
    for v in (max(2, lg["num_leaves"] // 2), lg["num_leaves"] * 2):
        P.append(("lightgbm", "num_leaves", str(v), {**lg, "num_leaves": int(v)}))
    for f in (0.1, 10.0):
        P.append(("lightgbm", "min_child_samples", f"x{f:g}", {**lg, "min_child_samples": max(1, int(round(lg["min_child_samples"] * f)))}))
    P.append(("xgboost", "selected", "-", xg))
    for f in (0.5, 2.0):
        P.append(("xgboost", "learning_rate", f"x{f:g}", {**xg, "learning_rate": xg["learning_rate"] * f}))
    for v in (xg["max_depth"] - 2, xg["max_depth"] + 2):
        P.append(("xgboost", "max_depth", str(v), {**xg, "max_depth": int(v)}))
    for f in (0.1, 10.0):
        P.append(("xgboost", "min_child_weight", f"x{f:g}", {**xg, "min_child_weight": xg["min_child_weight"] * f}))
    P.append(("catboost", "selected", "-", cb))
    for f in (0.5, 2.0):
        P.append(("catboost", "learning_rate", f"x{f:g}", {**cb, "learning_rate": cb["learning_rate"] * f}))
    for v in (cb["depth"] - 2, cb["depth"] + 2):
        P.append(("catboost", "depth", str(v), {**cb, "depth": int(v)}))
    for f in (0.1, 10.0):
        P.append(("catboost", "l2_leaf_reg", f"x{f:g}", {**cb, "l2_leaf_reg": cb["l2_leaf_reg"] * f}))
    P.append(("ft_transformer", "selected", "-", ft))
    widths = [64, 96, 128, 192]
    i = widths.index(ft["d"]) if ft["d"] in widths else 1
    for v in [widths[j] for j in (i - 1, i + 1) if 0 <= j < len(widths)]:
        P.append(("ft_transformer", "d (width)", str(v), {**ft, "d": v}))
    for v in (ft["n_blocks"] - 1, ft["n_blocks"] + 1):
        if v >= 1:
            P.append(("ft_transformer", "n_blocks", str(v), {**ft, "n_blocks": v}))
    for f in (0.5, 2.0):
        P.append(("ft_transformer", "lr", f"x{f:g}", {**ft, "lr": ft["lr"] * f}))
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "ab"], default="ab")
    ap.add_argument("--learners", nargs="+", default=["logreg", "lightgbm", "xgboost", "catboost", "ft_transformer"])
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = V.Logger(OUT / f"log_{a.part}{'_resume' if a.resume else ''}.txt")
    d = V.load_data()
    from kkchurn.study import FITTERS
    feats, cat = list(d["feats"]), list(d["cat"])
    Xf, Xm, y, ym = d["Xf"], d["Xm"], d["y_feb"], d["y_mar"]
    tr, va = d["dev_tr"], d["dev_va"]
    cf = V.idx_of(d)["conformal"]
    params = V.tuned_params()

    def evaluate(m):
        return dict(march_ap=float(average_precision_score(ym, m.predict(Xm))),
                    feb_holdout_ap=float(average_precision_score(y[cf], m.predict(Xf[cf]))))

    if "a" in a.part:
        rows = []
        for learner, hp, setting, prm in perturbations(params):
            if learner not in a.learners:
                continue
            m = FITTERS[learner](Xf[tr], y[tr], Xf[va], y[va], feats, cat, prm, 11)
            r = dict(learner=learner, hyperparameter=hp, setting=setting, params=json.dumps(prm), best_iter=m.best_iter, **evaluate(m))
            rows.append(r)
            log(json.dumps(r))
            pd.DataFrame(rows).to_csv(OUT / "oat_sensitivity.csv", index=False)
        df = pd.DataFrame(rows)
        base = df[df.hyperparameter == "selected"].set_index("learner")
        df["delta_march_ap_vs_selected"] = df.march_ap - df.learner.map(base.march_ap)
        df["delta_feb_ap_vs_selected"] = df.feb_holdout_ap - df.learner.map(base.feb_holdout_ap)
        df.to_csv(OUT / "oat_sensitivity.csv", index=False)
    if "b" in a.part:
        tri = pd.read_csv(V.STUDY / "E2_tuning_trials.csv")
        rows = []
        prev = OUT / "tuning_trials_with_march_ap.csv"
        if a.resume and prev.exists():
            rows = pd.read_csv(prev).to_dict("records")
            log(f"resume: {len(rows)} trial re-fits already on disk")
        done = {(r["learner"], int(r["trial"])) for r in rows}
        for learner in a.learners:
            for _, t in tri[tri.model == learner].iterrows():
                if (learner, int(t.trial)) in done:
                    continue
                prm = json.loads(t.params)
                m = FITTERS[learner](Xf[tr], y[tr], Xf[va], y[va], feats, cat, prm, 20170331)
                ll = log_loss(y[va], np.clip(m.predict(Xf[va]), 1e-7, 1 - 1e-7), labels=[0, 1])
                r = dict(learner=learner, trial=int(t.trial), valid_logloss_study=float(t.valid_logloss), valid_logloss_refit=float(ll),
                         params=t.params, **evaluate(m))
                rows.append(r)
                log(json.dumps(r))
                pd.DataFrame(rows).to_csv(OUT / "tuning_trials_with_march_ap.csv", index=False)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "tuning_trials_with_march_ap.csv", index=False)
        summ = []
        for learner, g in df.groupby("learner"):
            sel = g.loc[g.valid_logloss_study.idxmin()]
            summ.append(dict(learner=learner, trials=len(g), selected_trial=int(sel.trial), march_ap_selected=sel.march_ap,
                             march_ap_best_trial=g.march_ap.max(), march_ap_worst_trial=g.march_ap.min(),
                             march_ap_median=g.march_ap.median(), rank_of_selected_by_march_ap=int((g.march_ap > sel.march_ap).sum() + 1),
                             spearman_neg_logloss_vs_march_ap=float(stats.spearmanr(-g.valid_logloss_study, g.march_ap)[0]) if len(g) > 2 else np.nan,
                             spearman_feb_ap_vs_march_ap=float(stats.spearmanr(g.feb_holdout_ap, g.march_ap)[0]) if len(g) > 2 else np.nan,
                             max_abs_logloss_refit_diff=float((g.valid_logloss_refit - g.valid_logloss_study).abs().max())))
        s = pd.DataFrame(summ)
        s.to_csv(OUT / "tuning_trials_summary.csv", index=False)
        log(s.to_string())


if __name__ == "__main__":
    main()
