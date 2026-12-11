"""Shared helpers for the v5 extra experiments (runs/v5_extra/<experiment>/).

Data are prepared with the project's own kkchurn.study.prepare(), with two path redirections so that nothing under
runs/study_full is written: outputs/logs go to runs/v5_extra/_prep and feature snapshots are rebuilt into
work/features/v5_extra. The transaction / user_logs Parquet buckets of study_full are reused read-only
(signature-checked by the project code). Protocol: Feb cohort (train.csv) with the 60/15/10/15 split (seed 20170331),
cutoffs 2017-01-31 / 2017-02-28, main transaction release only (transactions_v2 decision logged).
"""
from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "v5_extra"
STUDY = ROOT / "runs" / "study_full"
DATA = OUT / "_data" / "kkbox_matrices.npz"
SEEDS = [11, 22, 33, 44, 55]
COSTS = [(c_fn, c_abs) for c_fn in (2.0, 5.0, 10.0, 20.0) for c_abs in (0.25, 0.5, 1.0)]


def tuned_params():
    return json.loads((STUDY / "E2_tuned_params.json").read_text())


def prepare_v5():
    """Run the project's prepare() with redirected output / feature dirs; returns ctx."""
    from kkchurn import config as C
    from kkchurn import study as S

    class PathsV5(C.Paths):
        def __init__(self, cfg):
            super().__init__(cfg)               # run_name 'study_full' -> reuse its buckets
            self.feat_dir = self.work_root / "features" / "v5_extra"
            self.out_dir = OUT / "_prep"
            self.model_dir = self.out_dir / "models"

    S.Paths = PathsV5
    cfg = C.load_config(ROOT / "configs" / "full.yaml", {"run_name": "study_full", "use_transactions_v2": "never"})
    ctx = S.prepare(cfg)
    return ctx, cfg


def load_data(rebuild=False):
    """Matrices for all experiments; built once from prepare_v5() and cached under runs/v5_extra/_data."""
    if DATA.exists() and not rebuild:
        z = np.load(DATA, allow_pickle=True)
        return {k: z[k] for k in z.files}
    import polars as pl
    from kkchurn import saga as SG
    from kkchurn.study import X_of
    ctx, cfg = prepare_v5()
    G = ctx.groups
    feats = G["T"] + G["M"] + G["L"]
    st = ctx.mar_stale
    d = dict(
        feats=np.array(feats), cat=np.array(ctx.cat),
        Xf=X_of(ctx.feb, feats), Xm=X_of(ctx.mar, feats), Xs=X_of(st, feats),
        y_feb=ctx.y_feb, y_mar=ctx.y_mar, returning=ctx.returning,
        dev_tr=ctx.dev_tr, dev_va=ctx.dev_va,
        g_feb=SG.group_of(ctx.feb["days_since_first_txn"].cast(pl.Float64).to_numpy()),
        g_mar=SG.group_of(ctx.mar["days_since_first_txn"].cast(pl.Float64).to_numpy()),
        # history of March subscribers as seen at the Feb cutoff (stale snapshot) and Mar cutoff (fresh)
        mar_hist_at_feb=st["has_txn_history"].to_numpy().astype(bool),
        mar_ntxn90_at_feb=st["n_txn_90d"].fill_null(0).to_numpy(),
        mar_hist_at_mar=ctx.mar["has_txn_history"].to_numpy().astype(bool),
        use_v2=np.array(False),  # forced: use_transactions_v2="never" (main release only)
        **{f"idx_{k}": v for k, v in ctx.idx.items()})
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DATA, **d)
    return d


def idx_of(d):
    return {k[4:]: d[k] for k in d if k.startswith("idx_")}


def hardware():
    import psutil
    info = dict(platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(),
                ram_gb=round(psutil.virtual_memory().total / 2**30, 1), python=sys.version.split()[0])
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:  # noqa: BLE001
        pass
    return info


class RSSSampler:
    """Peak resident set size of this process (incl. children) sampled every `dt` seconds."""

    def __init__(self, dt=0.05):
        import psutil
        self.p, self.dt, self.peak, self._stop = psutil.Process(), dt, 0, False

    def _rss(self):
        r = self.p.memory_info().rss
        for c in self.p.children(recursive=True):
            try:
                r += c.memory_info().rss
            except Exception:  # noqa: BLE001
                pass
        return r

    def __enter__(self):
        self.base = self._rss()
        self.peak = self.base
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        self.t0 = time.perf_counter()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self._rss())
            time.sleep(self.dt)

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
        self._stop = True
        self.t.join()
        self.peak = max(self.peak, self._rss())
        self.peak_gb, self.base_gb = self.peak / 2**30, self.base / 2**30
        self.delta_gb = self.peak_gb - self.base_gb


class Logger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg):
        line = f"[{time.time() - self.t0:8.1f}s] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def platt_fit(p_raw, y):
    from kkchurn import modeling as MD
    sc = MD.Scorer(None, {}, None, None)
    sc.fit_platt(p_raw, y)
    return sc
