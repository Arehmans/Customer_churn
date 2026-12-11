"""Configuration: defaults, YAML loading, derived paths."""
from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "kkbox-churn-prediction-challenge"

DEFAULTS = dict(
    run_name="smoke",
    run_mode="smoke",                 # "smoke" (hash-sampled customers) | "full" (all customers)
    data_source="kaggle",             # "kaggle" (real files under input_root) | "fixture" (synthetic, for tests)
    fixture_variant="A",              # A: .7z archives, transactions.csv covers both cutoffs; B: CSVs, needs v2
    fixture_n_customers=6000,
    input_root="data/raw",            # where setup_data.py puts the Kaggle downloads
    work_root="work",                 # extraction + Parquet buckets + feature snapshots
    runs_root="runs",                 # outputs
    dataset_root_override=None,       # set if several candidate dataset roots exist under input_root
    use_transactions_v2="auto",       # "auto" | "never" | "always"
    feb_cutoff="2017-01-31",
    mar_cutoff="2017-02-28",
    n_buckets=32,
    csv_block_bytes=64 << 20,
    smoke_sample_fraction=0.02,
    sample_hash_seed=7919,
    bucket_hash_seed=0,
    split_fractions={"dev": 0.60, "calib": 0.15, "thresh": 0.10, "conformal": 0.15},
    master_seed=20170331,
    ensemble_seeds=[11, 22, 33, 44, 55],
    lgb_params=dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                    metric="binary_logloss", verbose=-1),
    lgb_max_rounds=2000,
    lgb_early_stopping=100,
    lgb_inner_valid_frac=0.10,
    lgb_num_threads=0,                # 0 = all cores
    lr_C=1.0,
    conformal_alpha=0.10,
    alpha_grid=[0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30],
    ece_bins=15,
    bootstrap_reps=200,
    bootstrap_seed=4242,
)


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
        cfg["config_file"] = str(Path(path).resolve())
    _deep_update(cfg, overrides or {})
    assert cfg["run_mode"] in ("smoke", "full"), cfg["run_mode"]
    assert cfg["data_source"] in ("kaggle", "fixture"), cfg["data_source"]
    assert cfg["use_transactions_v2"] in ("auto", "never", "always")
    return cfg


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


class Paths:
    """All directories of one run. Inputs are only ever read from input_root (never from work/ or runs/)."""

    def __init__(self, cfg: dict):
        tag = cfg["run_name"]
        self.input_root = _abs(cfg["input_root"])
        self.work_root = _abs(cfg["work_root"])
        self.runs_root = _abs(cfg["runs_root"])
        self.extract_dir = self.work_root / "extract"
        self.bucket_dir = self.work_root / "buckets" / tag
        self.feat_dir = self.work_root / "features" / tag
        self.out_dir = self.runs_root / tag
        self.model_dir = self.out_dir / "models"

    def make(self):
        for d in (self.extract_dir, self.bucket_dir, self.feat_dir, self.out_dir, self.model_dir):
            d.mkdir(parents=True, exist_ok=True)

    def excluded_roots(self):
        return [self.work_root, self.runs_root]

    def as_dict(self):
        return {k: str(v) for k, v in vars(self).items()}


EPOCH = dt.date(1970, 1, 1)


def epoch_days(d: dt.date) -> int:
    return (d - EPOCH).days


def yyyymmdd(d: dt.date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def ymd_to_date(v: int) -> dt.date:
    return dt.datetime.strptime(str(int(v)), "%Y%m%d").date()
