"""Run the KKBox churn benchmark.

  python run_all.py --config configs/smoke.yaml            # real data, 2% customer sample
  python run_all.py --config configs/full.yaml             # real data, all customers
  python run_all.py --config configs/fixture.yaml --variant A   # synthetic fixture + self-tests
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kkchurn.config import PROJECT_ROOT, load_config  # noqa: E402
from kkchurn.fixture import fixture_overrides, make_fixture  # noqa: E402
from kkchurn.pipeline import run  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", choices=["A", "B"], help="fixture variant (fixture config only)")
    ap.add_argument("--mode", choices=["smoke", "full"], help="override run_mode")
    ap.add_argument("--run-name", help="override run_name (output folder runs/<name>)")
    ap.add_argument("--reuse-fixture", action="store_true", help="do not regenerate the fixture (tests reuse paths)")
    ap.add_argument("--bootstrap-reps", type=int)
    a = ap.parse_args(argv)

    over = {}
    if a.mode:
        over["run_mode"] = a.mode
    if a.bootstrap_reps is not None:
        over["bootstrap_reps"] = a.bootstrap_reps
    cfg = load_config(a.config, over)
    if cfg["data_source"] == "fixture":
        variant = a.variant or cfg["fixture_variant"]
        base = PROJECT_ROOT / "work" / "fixtures"
        lay_over = fixture_overrides(base, variant)
        info = Path(lay_over["fixture_info"])
        if not (a.reuse_fixture and info.exists()):
            make_fixture(base, variant, n_customers=cfg["fixture_n_customers"])
        over.update(lay_over, fixture_variant=variant, run_name=f"fixture_{cfg['run_mode']}_{variant}")
        cfg = load_config(a.config, over)
    if a.run_name:
        cfg["run_name"] = a.run_name
    ctx = run(cfg)
    print(f"\nReport: {ctx.paths.out_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
