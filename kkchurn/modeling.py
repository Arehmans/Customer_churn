"""February splits, models, Platt calibration, thresholds, split conformal. Everything is fitted on February only."""
from __future__ import annotations

import math
import os
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .logutil import log


# ------------------------------------------------------------------ splits
def february_splits(y: np.ndarray, fractions: dict, seed: int, inner_valid_frac: float):
    """Stratified disjoint dev / calib / thresh / conformal subsets, plus an early-stopping split inside dev."""
    rng = np.random.default_rng(seed)
    names = list(fractions)
    cum = np.cumsum([fractions[k] for k in names])
    assert abs(cum[-1] - 1) < 1e-9
    split = np.empty(len(y), dtype=object)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        bounds = np.round(cum * len(idx)).astype(int)
        for k, lo, hi in zip(names, np.r_[0, bounds[:-1]], bounds):
            split[idx[lo:hi]] = k
    assert all(s in names for s in split), "unassigned February rows"
    idx = {k: np.flatnonzero(split == k) for k in names}
    dev = idx["dev"].copy()
    rng.shuffle(dev)
    va = np.zeros(len(dev), bool)
    for cls in (0, 1):
        d = dev[y[dev] == cls]
        va[np.isin(dev, d[: int(round(inner_valid_frac * len(d)))])] = True
    return idx, dev[~va], dev[va]


# ------------------------------------------------------------------ preprocessing + logistic regression
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lo=0.5, hi=99.5):
        self.lo, self.hi = lo, hi

    def fit(self, X, y=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanpercentile(X, [self.lo, self.hi], axis=0)
        self.lo_ = np.where(np.isnan(lo), -np.inf, lo)
        self.hi_ = np.where(np.isnan(hi), np.inf, hi)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


def make_logreg(features, cat_features, C):
    num_idx = [i for i, c in enumerate(features) if c not in cat_features]
    cat_idx = [i for i, c in enumerate(features) if c in cat_features]
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("winsor", Winsorizer()),
                              ("impute", SimpleImputer(strategy="median", add_indicator=True,
                                                       keep_empty_features=True)),
                              ("scale", StandardScaler())]), num_idx),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=-1)),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.001))]), cat_idx)])),
        ("clf", LogisticRegression(C=C, max_iter=3000)),
    ])


def train_lgb(X, y, tr, va, features, cat_features, params, seed, max_rounds, early_stopping, num_threads):
    p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed,
             num_threads=num_threads or os.cpu_count() or 4)
    dtr = lgb.Dataset(X[tr], y[tr], feature_name=list(features), categorical_feature=list(cat_features),
                      free_raw_data=False)
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    return lgb.train(p, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(0)])


# ------------------------------------------------------------------ probability helpers
def eps_clip(p):
    return np.clip(p, 1e-7, 1 - 1e-7)


def logit(p):
    p = eps_clip(p)
    return np.log(p / (1 - p))


class Scorer:
    """Raw scores of every model on a feature matrix (no labels involved)."""

    def __init__(self, logreg, boosters: dict, single_seed: int, prevalence: float):
        self.logreg, self.boosters, self.single_seed, self.prevalence = logreg, boosters, single_seed, prevalence
        self.platt_a = self.platt_b = None

    def fit_platt(self, p_raw, y):
        m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_raw).reshape(-1, 1), y)
        self.platt_a, self.platt_b = float(m.coef_[0, 0]), float(m.intercept_[0])

    def platt(self, p):
        return 1 / (1 + np.exp(-(self.platt_a * logit(p) + self.platt_b)))

    def score(self, X) -> dict:
        b1 = self.boosters[self.single_seed]
        single = b1.predict(X, num_iteration=b1.best_iteration)
        ens = np.mean([b.predict(X, num_iteration=b.best_iteration) for b in self.boosters.values()], axis=0)
        out = {"baseline_prevalence": np.full(len(X), self.prevalence),
               "logreg": self.logreg.predict_proba(X)[:, 1],
               "lgb_single": single, "lgb_ensemble_raw": ens}
        if self.platt_a is not None:
            out["lgb_ensemble_platt"] = self.platt(ens)
        return out


# ------------------------------------------------------------------ thresholds
def f1_opt_threshold(y, s):
    prec, rec, thr = precision_recall_curve(y, s)
    denom = prec[:-1] + rec[:-1]
    f1 = np.where(denom > 0, 2 * prec[:-1] * rec[:-1] / np.where(denom > 0, denom, 1), 0)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


# ------------------------------------------------------------------ split conformal (LAC score 1 - p_hat(y))
def conformal_qhat(scores, alpha):
    n = len(scores)
    if n == 0:
        return 1.0
    level = math.ceil((n + 1) * (1 - alpha)) / n
    return 1.0 if level > 1 else float(np.quantile(scores, level, method="higher"))


def fit_conformal(p, y, alpha):
    s_true = np.where(y == 1, 1 - p, p)
    return dict(alpha=alpha, qhat_marginal=conformal_qhat(s_true, alpha),
                qhat_class0=conformal_qhat(s_true[y == 0], alpha),
                qhat_class1=conformal_qhat(s_true[y == 1], alpha), n=int(len(y)))


def conformal_sets(p, c, kind):
    """Returns (class 0 in set, class 1 in set). kind: 'marginal' or 'mondrian' (label-conditional)."""
    if kind == "marginal":
        q0 = q1 = c["qhat_marginal"]
    else:
        q0, q1 = c["qhat_class0"], c["qhat_class1"]
    return p <= q0, (1 - p) <= q1


def abstain_conformal(p, cal, kind):
    inc0, inc1 = conformal_sets(p, cal, kind)
    decided = inc0 ^ inc1                 # singleton sets only; empty or two-class sets abstain
    return decided, inc1 & ~inc0, inc0, inc1


def abstain_confidence(p, tau):
    return np.maximum(p, 1 - p) >= tau, p >= 0.5


def matched_confidence_tau(p, target_coverage):
    """tau such that the share of February conformal-subset rows with max(p,1-p) >= tau is ~ target_coverage."""
    conf = np.maximum(p, 1 - p)
    if target_coverage >= 1:
        return 0.0
    if target_coverage <= 0:
        return 1.0 + 1e-9
    return float(np.quantile(conf, 1 - target_coverage, method="lower"))


def log_choices(thresholds, conformal, tau):
    log(f"thresholds (February threshold subset): {thresholds}")
    log(f"conformal: {conformal}")
    log(f"matched confidence taus: {tau}")
