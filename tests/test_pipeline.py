"""End-to-end pipeline on the synthetic fixtures (both variants, full and smoke), plus conformal/threshold units."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kkchurn import modeling as MD
from kkchurn.config import load_config
from kkchurn.fixture import fixture_overrides, make_fixture
from kkchurn.pipeline import run

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ["results.csv", "ablations.csv", "confusion_matrices.csv", "cohort_overlap.csv", "march_subgroups.csv",
            "march_probability_table.csv", "march_decision_table.csv", "march_abstention_table.csv",
            "march_probability_by_subgroup.csv", "bootstrap_march.csv", "pr_curves_march.png",
            "calibration_march.png", "risk_coverage_march.png", "run_config.json", "frozen_choices.json",
            "self_tests.csv", "index.html", "run_log.txt"]


def _run(tmp_path, variant, mode, regenerate=True):
    if regenerate:
        make_fixture(tmp_path, variant, n_customers=4000)
    over = dict(fixture_overrides(tmp_path, variant), fixture_variant=variant, run_mode=mode,
                run_name=f"fx_{mode}_{variant}", bootstrap_reps=10)
    return run(load_config(ROOT / "configs" / "fixture.yaml", over))


@pytest.mark.parametrize("variant,mode", [("A", "full"), ("A", "smoke"), ("B", "full"), ("B", "smoke")])
def test_pipeline_on_fixture(tmp_path, variant, mode):
    ctx = _run(tmp_path, variant, mode)
    out = ctx.paths.out_dir
    for f in EXPECTED:
        assert (out / f).exists(), f
    tests = pd.read_csv(out / "self_tests.csv")
    assert tests.passed.all(), tests[~tests.passed]
    rc = json.loads((out / "run_config.json").read_text())
    assert rc["status"] == "completed"
    assert rc["config"]["ensemble_seeds"] == [11, 22, 33]
    assert all("source_path" in s for s in rc["sources"].values())
    assert rc["transactions_v2_decision"]["use_transactions_v2"] is (variant == "B")
    res = pd.read_csv(out / "results.csv")
    assert set(res.subgroup) >= {"all", "returning_ids", "unseen_ids"}
    assert set(res.model) >= {"baseline_prevalence", "logreg", "lgb_single", "lgb_ensemble_raw", "lgb_ensemble_platt"}
    # churn recall over all churners <= recall among decided (abstentions count as misses)
    ab = res[(res.eval_set == "march_out_of_time") & (res.subgroup == "all") & (res.metric_type == "abstention")]
    piv = ab.pivot_table(index="rule", columns="metric", values="value")
    assert (piv["churn_recall_all_churners"] <= piv["decided_recall"].fillna(1) + 1e-12).all()
    # frozen choices were written before March scoring and match
    frozen = json.loads((out / "frozen_choices.json").read_text())
    assert frozen == ctx.frozen
    if mode == "smoke":
        assert ctx.feb.height < json.loads((tmp_path / variant / "fixture_info.json").read_text())["n_feb"]


def test_rerun_reuses_extraction_and_buckets(tmp_path):
    _run(tmp_path, "A", "full")
    ctx = _run(tmp_path, "A", "full", regenerate=False)
    log = (ctx.paths.out_dir / "run_log.txt").read_text(encoding="utf-8")
    assert "reusing extraction" in log and "reusing Parquet buckets" in log


def test_cli_fixture_run():
    r = subprocess.run([sys.executable, str(ROOT / "run_all.py"), "--config", str(ROOT / "configs" / "fixture.yaml"),
                        "--variant", "B", "--mode", "smoke", "--bootstrap-reps", "5"],
                       capture_output=True, text=True, cwd=ROOT, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "SYNTHETIC FIXTURE" in r.stdout


def test_conformal_quantile_and_sets():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < p).astype(int)
    c = MD.fit_conformal(p, y, 0.1)
    inc0, inc1 = MD.conformal_sets(p, c, "marginal")
    covered = np.where(y == 1, inc1, inc0)
    assert covered.mean() >= 0.89                      # exchangeable in-sample check
    dec, yhat, _, _ = MD.abstain_conformal(p, c, "marginal")
    assert np.array_equal(dec, inc0 ^ inc1)
    assert np.array_equal(yhat[dec], inc1[dec])         # singleton -> its sole class


def test_matched_confidence_tau_hits_target():
    p = np.linspace(0.001, 0.999, 10001)
    tau = MD.matched_confidence_tau(p, 0.4)
    assert abs(np.mean(np.maximum(p, 1 - p) >= tau) - 0.4) < 0.01


def test_split_disjoint():
    y = np.r_[np.zeros(900, int), np.ones(100, int)]
    idx, tr, va = MD.february_splits(y, {"dev": 0.6, "calib": 0.15, "thresh": 0.1, "conformal": 0.15}, 1, 0.1)
    allix = np.concatenate(list(idx.values()))
    assert len(allix) == 1000 and len(np.unique(allix)) == 1000
    assert set(tr) | set(va) == set(idx["dev"]) and not set(tr) & set(va)
    assert abs(y[idx["calib"]].mean() - 0.1) < 0.01
