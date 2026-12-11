"""FT-Transformer (Gorishniy et al., NeurIPS 2021) for binary classification, minimal re-implementation in PyTorch.

Numeric features: quantile-normalised on the development data (NaN -> 0 plus a learned missing embedding per feature).
Categorical features: integer codes from the development data (unseen/missing -> 0)."""
from __future__ import annotations

import math

import numpy as np


class FTPreprocessor:
    def __init__(self, features, cat_features, n_quantiles=256):
        self.features, self.cat = list(features), set(cat_features)
        self.num_idx = [i for i, f in enumerate(self.features) if f not in self.cat]
        self.cat_idx = [i for i, f in enumerate(self.features) if f in self.cat]
        self.nq = n_quantiles

    def fit(self, X):
        Xn = X[:, self.num_idx]
        qs = np.linspace(0, 1, self.nq)
        self.q_ = [np.unique(np.nanquantile(Xn[:, j], qs)) if np.isfinite(Xn[:, j]).any() else np.array([0.0])
                   for j in range(Xn.shape[1])]
        self.cat_maps_ = []
        for j in self.cat_idx:
            vals = np.unique(X[np.isfinite(X[:, j]), j])
            self.cat_maps_.append({v: k + 1 for k, v in enumerate(vals)})
        return self

    def transform(self, X):
        Xn = X[:, self.num_idx]
        out = np.zeros(Xn.shape, np.float32)
        miss = ~np.isfinite(Xn)
        for j, q in enumerate(self.q_):
            col = Xn[:, j]
            if len(q) > 1:
                r = np.interp(np.nan_to_num(col, nan=q[0]), q, np.linspace(0, 1, len(q)))
                out[:, j] = (r - 0.5) * 2 * math.sqrt(3)
        out[miss] = 0
        cats = np.zeros((len(X), len(self.cat_idx)), np.int64)
        for k, (j, mp) in enumerate(zip(self.cat_idx, self.cat_maps_)):
            cats[:, k] = [mp.get(v, 0) for v in X[:, j]]
        return out, miss.astype(np.float32), cats

    def cat_cardinalities(self):
        return [len(m) + 1 for m in self.cat_maps_]


def make_model(n_num, cat_cards, d=128, n_blocks=3, heads=8, attn_dropout=0.2, ffn_dropout=0.1):
    import torch
    import torch.nn as nn

    class FTT(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(n_num, d) * 0.02)
            self.b = nn.Parameter(torch.zeros(n_num, d))
            self.miss = nn.Parameter(torch.zeros(n_num, d))
            self.cat_emb = nn.ModuleList([nn.Embedding(c, d) for c in cat_cards])
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=int(d * 4 / 3), dropout=ffn_dropout,
                                               activation="gelu", batch_first=True, norm_first=True)
            layer.self_attn.dropout = attn_dropout
            self.enc = nn.TransformerEncoder(layer, n_blocks, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

        def forward(self, xn, xm, xc):
            tok = xn.unsqueeze(-1) * self.w + self.b + xm.unsqueeze(-1) * self.miss
            toks = [tok] + [e(xc[:, k]).unsqueeze(1) for k, e in enumerate(self.cat_emb)]
            h = torch.cat([self.cls.expand(len(xn), -1, -1)] + toks, dim=1)
            return self.head(self.enc(h)[:, 0]).squeeze(-1)

    return FTT()


class FTTransformerClassifier:
    def __init__(self, features, cat_features, d=128, n_blocks=3, lr=1e-4, weight_decay=1e-5, batch=1024,
                 max_epochs=12, patience=2, seed=0, attn_dropout=0.2, ffn_dropout=0.1, device=None):
        self.kw = dict(d=d, n_blocks=n_blocks, attn_dropout=attn_dropout, ffn_dropout=ffn_dropout)
        self.features, self.cat_features = features, cat_features
        self.lr, self.wd, self.batch, self.max_epochs, self.patience, self.seed = lr, weight_decay, batch, max_epochs, patience, seed
        self.device = device

    def fit(self, X, y, Xva, yva, log=print):
        import torch
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dev_ = dev
        self.pre_ = FTPreprocessor(self.features, self.cat_features).fit(X)
        tr = [torch.as_tensor(a) for a in self.pre_.transform(X)]
        va = [torch.as_tensor(a) for a in self.pre_.transform(Xva)]
        ytr = torch.as_tensor(y, dtype=torch.float32)
        self.model_ = make_model(tr[0].shape[1], self.pre_.cat_cardinalities(), **self.kw).to(dev)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.wd)
        lossf = torch.nn.BCEWithLogitsLoss()
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        self.history_ = []
        for ep in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(len(ytr), generator=g)
            for i in range(0, len(perm), self.batch):
                ix = perm[i:i + self.batch]
                opt.zero_grad()
                out = self.model_(*(a[ix].to(dev) for a in tr))
                loss = lossf(out, ytr[ix].to(dev))
                loss.backward()
                opt.step()
            p = self._predict_t(va)
            from sklearn.metrics import log_loss
            ll = log_loss(yva, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])
            self.history_.append(ll)
            log(f"    FT-Transformer epoch {ep}: valid log loss {ll:.5f}")
            if ll < best - 1e-5:
                best, bad = ll, 0
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        self.best_valid_logloss_ = best
        return self

    def _predict_t(self, ts):
        import torch
        self.model_.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(ts[0]), 8192):
                outs.append(torch.sigmoid(self.model_(*(a[i:i + 8192].to(self.dev_) for a in ts))).cpu().numpy())
        return np.concatenate(outs)

    def predict_proba(self, X):
        import torch
        p = self._predict_t([torch.as_tensor(a) for a in self.pre_.transform(X)])
        return np.c_[1 - p, p]
