"""SAGA: Shift-Adjusted, Group-conditional Abstention for churn prediction under temporal shift (method A).

Setting. A model is trained and calibrated on month S (February) and applied to month T (March). Between months the
churn rate changes, and it changes differently in customer groups g (here: established vs new customers, a label-free
grouping computable at prediction time). We assume *group-conditional label shift*:
    P_T(x | y, g) = P_S(x | y, g)   while   P_T(g) and P_T(y | g) may differ from S.

Method.
1. Group-wise calibration: Platt scaling per group on the February calibration subset -> p_S(y=1 | x, g).
2. Group-wise prior estimation: EM (Saerens et al. 2002) on the *unlabeled* March scores of each group gives
   pi_T(g); the source prior pi_S(g) is the group's churn rate in the calibration subset.
3. Prior adjustment: p_T(y=1|x,g) = Bayes re-weighting of p_S by pi_T(g)/pi_S(g).
4. Group x label Mondrian conformal with the adjusted score s(x, y) = 1 - p_T(y | x, g), fitted on the February
   conformal subset. Because the score is a fixed function and X | (y, g) does not change, the coverage of each
   (group, class) cell is preserved under the assumed shift (Vovk's label-conditional / Mondrian validity), unlike
   marginal conformal, whose coverage depends on the class mix.
   Note: within a (group, class) cell the prior adjustment is a monotone map of the score, so the Mondrian *sets*
   equal those of unadjusted group x label Mondrian. The estimated March priors therefore act through (a) the
   adjusted probabilities that are reported/used for probability metrics, and (b) the cost-aware choice of levels
   in step 6. The ablations isolate each part.
5. Decisions: singleton set -> predict that class; empty or two-class set -> abstain (route to review).
6. Cost-aware levels: class-wise miscoverage levels (alpha_0, alpha_1) are chosen on the February threshold subset
   to minimise the *estimated March* cost  c_FN * FN + c_FP * FP + c_abs * abstentions, where each February row is
   importance-weighted by w(g, y) = P_T(g) P_T(y|g) / (P_S(g) P_S(y|g)), with P_T(g) counted on unlabeled March
   and P_T(y|g) from step 2. No March labels are used anywhere.

Ablations: no groups (single group), no prior adjustment, fixed alpha (0.10, 0.10) instead of cost-aware levels.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression

from .modeling import conformal_qhat, logit

ALPHA_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def em_prior(p, prior_src, iters=500, tol=1e-9):
    q = prior_src
    for _ in range(iters):
        w1, w0 = q / prior_src, (1 - q) / (1 - prior_src)
        post = p * w1 / (p * w1 + (1 - p) * w0)
        qn = float(post.mean())
        if abs(qn - q) < tol:
            return qn
        q = qn
    return q


def prior_adjust(p, prior_src, prior_tgt):
    w1, w0 = prior_tgt / prior_src, (1 - prior_tgt) / (1 - prior_src)
    return p * w1 / (p * w1 + (1 - p) * w0)


class SAGA:
    def __init__(self, use_groups=True, use_prior_shift=True, cost_aware=True, c_fn=10.0, c_fp=1.0, c_abs=0.5,
                 fixed_alpha=(0.10, 0.10), alpha_grid=ALPHA_GRID, threshold_candidates=False):
        self.use_groups, self.use_prior_shift, self.cost_aware = use_groups, use_prior_shift, cost_aware
        self.threshold_candidates = threshold_candidates
        self.rule_ = "conformal"
        self.c_fn, self.c_fp, self.c_abs = c_fn, c_fp, c_abs
        self.fixed_alpha, self.alpha_grid = fixed_alpha, alpha_grid

    # -------------------------------------------------------------- helpers
    def _g(self, g):
        return g.astype(int) if self.use_groups else np.zeros(len(g), int)

    def _calibrate(self, p_raw, g):
        out = np.empty(len(p_raw))
        for k, (a, b) in self.platt_.items():
            m = g == k
            out[m] = 1 / (1 + np.exp(-(a * logit(p_raw[m]) + b)))
        return out

    def _adjusted(self, p_cal, g):
        if not self.use_prior_shift:
            return p_cal
        out = np.empty(len(p_cal))
        for k in self.groups_:
            m = g == k
            out[m] = prior_adjust(p_cal[m], self.pi_src_[k], self.pi_tgt_[k])
        return out

    def _sets(self, p_adj, g, alphas):
        inc0, inc1 = np.zeros(len(p_adj), bool), np.zeros(len(p_adj), bool)
        for k in self.groups_:
            m = g == k
            q0, q1 = self.qhat_[(k, 0, alphas[0])], self.qhat_[(k, 1, alphas[1])]
            inc0[m] = p_adj[m] <= q0          # score for y=0: 1 - (1 - p) = p
            inc1[m] = (1 - p_adj[m]) <= q1    # score for y=1: 1 - p
        return inc0, inc1

    # -------------------------------------------------------------- fit (February only + unlabeled March scores)
    def fit(self, p_raw_feb, y_feb, g_feb, idx_calib, idx_conf, idx_sel, p_raw_tgt_unlabeled, g_tgt):
        g_feb, g_tgt = self._g(g_feb), self._g(g_tgt)
        self.groups_ = sorted(set(np.unique(g_feb)) | set(np.unique(g_tgt)))
        # 1. group-wise Platt on calib
        self.platt_ = {}
        for k in self.groups_:
            m = idx_calib[g_feb[idx_calib] == k]
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_raw_feb[m]).reshape(-1, 1), y_feb[m])
            self.platt_[k] = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))
        p_cal_feb = self._calibrate(p_raw_feb, g_feb)
        p_cal_tgt = self._calibrate(p_raw_tgt_unlabeled, g_tgt)
        # 2. priors
        self.pi_src_, self.pi_tgt_, self.share_src_, self.share_tgt_ = {}, {}, {}, {}
        for k in self.groups_:
            mc = idx_calib[g_feb[idx_calib] == k]
            self.pi_src_[k] = float(y_feb[mc].mean())
            self.pi_tgt_[k] = em_prior(p_cal_tgt[g_tgt == k], self.pi_src_[k]) if self.use_prior_shift else self.pi_src_[k]
            self.share_src_[k] = float(np.mean(g_feb == k))
            self.share_tgt_[k] = float(np.mean(g_tgt == k))
        # 3-4. adjusted scores, group x label conformal quantiles for every alpha in the grid
        p_adj_feb = self._adjusted(p_cal_feb, g_feb)
        self.qhat_ = {}
        for k in self.groups_:
            for y in (0, 1):
                m = idx_conf[(g_feb[idx_conf] == k) & (y_feb[idx_conf] == y)]
                s = (1 - p_adj_feb[m]) if y == 1 else p_adj_feb[m]
                for a in set(self.alpha_grid) | set(self.fixed_alpha):
                    self.qhat_[(k, y, a)] = conformal_qhat(s, a)
        # 6. cost-aware class-wise levels on the selection subset, importance-weighted to March
        sel = idx_sel
        w = np.array([self._w(k, y) for k, y in zip(g_feb[sel], y_feb[sel])])
        self.selection_table_ = []
        if self.cost_aware:
            best = None
            for a0 in self.alpha_grid:
                for a1 in self.alpha_grid:
                    c = self._est_cost(p_adj_feb[sel], g_feb[sel], y_feb[sel], w, (a0, a1))
                    self.selection_table_.append(dict(alpha0=a0, alpha1=a1, est_cost=c))
                    if best is None or c < best[0] - 1e-12:
                        best = (c, (a0, a1))
            self.alphas_ = best[1]
            self.est_cost_ = best[0]
            if self.threshold_candidates:
                # no-abstention fallback: decide everyone with a cost-optimal threshold, if cheaper on February
                for t in np.linspace(0.005, 0.995, 199):
                    yh = p_adj_feb[sel] >= t
                    ys = y_feb[sel]
                    c = float(((self.c_fn * (~yh & (ys == 1)) + self.c_fp * (yh & (ys == 0))) * w).sum() / w.sum())
                    self.selection_table_.append(dict(threshold=float(t), est_cost=c))
                    if c < self.est_cost_ - 1e-12:
                        self.est_cost_, self.rule_, self.threshold_ = c, "threshold", float(t)
        else:
            self.alphas_ = tuple(self.fixed_alpha)
        self.p_adj_feb_ = p_adj_feb
        return self

    def _w(self, k, y):
        pt = self.pi_tgt_[k] if y == 1 else 1 - self.pi_tgt_[k]
        ps = self.pi_src_[k] if y == 1 else 1 - self.pi_src_[k]
        return (self.share_tgt_[k] * pt) / (self.share_src_[k] * ps) if ps > 0 and self.share_src_[k] > 0 else 0.0

    def _est_cost(self, p_adj, g, y, w, alphas):
        inc0, inc1 = self._sets(p_adj, g, alphas)
        dec = inc0 ^ inc1
        yhat = inc1 & ~inc0
        cost = (self.c_fn * (dec & ~yhat & (y == 1)) + self.c_fp * (dec & yhat & (y == 0)) + self.c_abs * (~dec)) * w
        return float(cost.sum() / w.sum())

    # -------------------------------------------------------------- predict
    def predict(self, p_raw, g):
        g = self._g(g)
        p_adj = self._adjusted(self._calibrate(p_raw, g), g)
        if self.rule_ == "threshold":
            yh = p_adj >= self.threshold_
            return dict(decided=np.ones(len(p_adj), bool), yhat=yh, inc0=~yh, inc1=yh, p_adj=p_adj)
        inc0, inc1 = self._sets(p_adj, g, self.alphas_)
        return dict(decided=inc0 ^ inc1, yhat=inc1 & ~inc0, inc0=inc0, inc1=inc1, p_adj=p_adj)

    def describe(self):
        return dict(use_groups=self.use_groups, use_prior_shift=self.use_prior_shift, cost_aware=self.cost_aware,
                    costs=dict(c_fn=self.c_fn, c_fp=self.c_fp, c_abs=self.c_abs), alphas=self.alphas_,
                    rule=self.rule_, threshold=getattr(self, "threshold_", None),
                    platt={str(k): v for k, v in self.platt_.items()},
                    pi_src={str(k): v for k, v in self.pi_src_.items()}, pi_tgt_est={str(k): v for k, v in self.pi_tgt_.items()},
                    share_src={str(k): v for k, v in self.share_src_.items()},
                    share_tgt={str(k): v for k, v in self.share_tgt_.items()})


def group_of(days_since_first_txn: np.ndarray, threshold_days: int = 60) -> np.ndarray:
    """Label-free customer group at prediction time: 1 = new/short history (first transaction < threshold days
    before the cutoff, or no history), 0 = established."""
    d = np.asarray(days_since_first_txn, float)
    return (~np.isfinite(d) | (d < threshold_days)).astype(int)


def cell_coverage(y, g, inc0, inc1):
    out = {}
    covered = np.where(y == 1, inc1, inc0)
    for k in np.unique(g):
        for c in (0, 1):
            m = (g == k) & (y == c)
            out[f"g{k}_y{c}"] = float(covered[m].mean()) if m.any() else math.nan
    return out
