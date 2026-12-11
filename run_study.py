"""Extended study for the paper (feature ablation, model comparison, drift, conformal variants, SHAP).

  python run_study.py --config configs\full.yaml --run-name study_full
  python run_study.py --config configs\fixture.yaml --variant A --trials 2 --seeds 11 22   # quick code-path check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kkchurn.config import PROJECT_ROOT, load_config  # noqa: E402
from kkchurn.fixture import fixture_overrides, make_fixture  # noqa: E402
from kkchurn.study import run_study  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", choices=["A", "B"])
    ap.add_argument("--run-name")
    ap.add_argument("--trials", type=int, default=12, help="random-search trials per model (equal budget)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    ap.add_argument("--models", nargs="+", default=["logreg", "lightgbm", "xgboost", "catboost", "ft_transformer"])
    ap.add_argument("--max-tune-rows", type=int, default=None, help="subsample dev rows during tuning only")
    ap.add_argument("--bootstrap-reps", type=int)
    ap.add_argument("--resume", action="store_true", help="reuse tuned params, cached predictions and E1 results")
    a = ap.parse_args(argv)
    over = {}
    if a.bootstrap_reps is not None:
        over["bootstrap_reps"] = a.bootstrap_reps
    cfg = load_config(a.config, over)
    if cfg["data_source"] == "fixture":
        variant = a.variant or cfg["fixture_variant"]
        base = PROJECT_ROOT / "work" / "fixtures_study"
        fo = fixture_overrides(base, variant)
        if not (a.resume and Path(fo["fixture_info"]).exists()):
            make_fixture(base, variant, n_customers=cfg["fixture_n_customers"])
        over.update(fo, fixture_variant=variant)
        cfg = load_config(a.config, over)
    cfg["run_name"] = a.run_name or ("study_" + cfg["run_name"] if cfg["data_source"] == "kaggle" else "study_fixture")
    run_study(cfg, models=a.models, n_trials=a.trials, seeds=tuple(a.seeds), ablation_seeds=tuple(a.seeds[:3]),
              max_tune_rows=a.max_tune_rows, resume=a.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())

