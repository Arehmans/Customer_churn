"""Synthetic fixture in the official KKBox churn schema, for testing discovery, extraction, cutoffs and the pipeline.

Deliberately includes:
* a decoy *Music Recommendation* dataset directory (train.csv with song_id/target, songs.csv), which must be rejected;
* a stale train.csv without is_churn inside the work directory, and a stale extraction folder without a manifest;
* cohort customers with no transactions at all;
* post-cutoff transactions carrying a sentinel plan_list_price (5555 in Feb 2017, 7777 after 2017-02-28);
* variant A: .7z archives, transactions.csv covers through 2017-02-28, transactions_v2.csv = March + duplicated Feb rows;
* variant B: extracted CSVs, transactions.csv ends 2017-02-14, transactions_v2.csv starts 2017-02-01 (exact-duplicate
  overlap), so v2 is required for the March cutoff.
Fixture metric values are synthetic and mean nothing as results.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import epoch_days

TX_ORDER = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid",
            "is_auto_renew", "transaction_date", "membership_expire_date", "is_cancel"]


def fixture_layout(base: Path, variant: str) -> dict:
    base = Path(base) / variant
    return dict(base=base, input_root=base / "input", work_root=base / "input" / "_work", runs_root=base / "runs",
                truth=base / "truth_transactions.csv", info=base / "fixture_info.json")


def make_fixture(base: Path, variant: str, seed: int = 123, n_customers: int = 6000) -> dict:
    lay = fixture_layout(base, variant)
    if lay["base"].exists():
        shutil.rmtree(lay["base"])
    rng = np.random.default_rng(seed)
    ds = lay["input_root"] / "kkbox-churn-prediction-challenge"
    (ds / "data" / "churn_comp_refresh").mkdir(parents=True)
    ids = np.array([f"FX{i:06d}" + "x" * 36 for i in range(n_customers)])
    risk = rng.normal(size=n_customers)
    start = rng.integers(epoch_days(dt.date(2015, 1, 1)), epoch_days(dt.date(2016, 12, 15)), n_customers)
    end_all = epoch_days(dt.date(2017, 3, 31))
    no_hist = rng.random(n_customers) < 0.04
    rows = []
    for i in range(n_customers):
        if no_hist[i]:
            continue
        t = int(start[i])
        auto = int(rng.random() < 1 / (1 + np.exp(risk[i])))
        pm = int(rng.choice([41, 39, 38, 36, 40]))
        plan = int(rng.choice([30, 30, 30, 7, 90]))
        price = {30: 149, 7: 35, 90: 447}[plan]
        expire = t + plan
        while t <= end_all:
            cancel = int(rng.random() < 0.02 + 0.06 * (risk[i] > 1))
            paid = price if rng.random() > 0.1 else int(price * 0.7)
            rows.append((ids[i], pm, plan, price, paid, auto, t, expire if not cancel else t, cancel))
            if rng.random() < 0.005 + 0.02 * max(risk[i], 0) and t > epoch_days(dt.date(2016, 6, 1)):
                break
            t = expire + int(rng.integers(-3, 4)) if auto else expire + int(rng.integers(-2, 25))
            expire = t + plan
    tx = pd.DataFrame(rows, columns=["msno", "payment_method_id", "payment_plan_days", "plan_list_price",
                                     "actual_amount_paid", "is_auto_renew", "tdays", "edays", "is_cancel"])

    def to_int(s):
        return pd.to_datetime(s, unit="D").dt.strftime("%Y%m%d").astype(int)

    tx["transaction_date"] = to_int(tx["tdays"])
    tx["membership_expire_date"] = to_int(tx["edays"])
    bad = rng.random(len(tx)) < 0.002                      # legacy placeholder expiry values seen in the real data
    tx.loc[bad, "membership_expire_date"] = 19700101
    tx.loc[tx["transaction_date"] > 20170228, "plan_list_price"] = 7777
    tx.loc[(tx["transaction_date"] > 20170131) & (tx["transaction_date"] <= 20170228), "plan_list_price"] = 5555
    tx = tx[TX_ORDER]
    tx.to_csv(lay["truth"], index=False)                    # outside the input root
    p_churn = 1 / (1 + np.exp(-(-2.6 + 1.3 * risk)))
    in_feb = rng.random(n_customers) < 0.70
    in_mar = np.where(in_feb, rng.random(n_customers) < 0.70, rng.random(n_customers) < 0.50)
    feb = pd.DataFrame({"msno": ids[in_feb], "is_churn": (rng.random(in_feb.sum()) < p_churn[in_feb]).astype(int)})
    mar = pd.DataFrame({"msno": ids[in_mar], "is_churn": (rng.random(in_mar.sum()) < p_churn[in_mar]).astype(int)})
    if variant == "A":
        v1 = tx[tx["transaction_date"] <= 20170228]
        v2 = pd.concat([tx[tx["transaction_date"] > 20170228],
                        tx[tx["transaction_date"].between(20170201, 20170228)].sample(200, random_state=1)])
    else:
        v1 = tx[tx["transaction_date"] <= 20170214]
        v2 = tx[tx["transaction_date"] >= 20170201]
    files = {"train.csv": (ds, feb), "train_v2.csv": (ds / "data" / "churn_comp_refresh", mar),
             "transactions.csv": (ds, v1), "transactions_v2.csv": (ds / "data" / "churn_comp_refresh", v2)}
    use_7z = variant == "A"
    for name, (d, df) in files.items():
        p = d / name
        df.to_csv(p, index=False)
        if use_7z:
            import py7zr
            with py7zr.SevenZipFile(str(p) + ".7z", "w") as z:
                z.write(p, arcname=name)
            p.unlink()
    # members_v3 and user_logs (for the extended study)
    pd.DataFrame({"msno": ids, "city": rng.integers(1, 22, n_customers), "bd": rng.integers(-5, 60, n_customers),
                  "gender": rng.choice(["male", "female", ""], n_customers), "registered_via": rng.choice([3, 4, 7, 9], n_customers),
                  "registration_init_time": pd.to_datetime(start, unit="D").strftime("%Y%m%d").astype(int)}
                 ).to_csv(ds / "members_v3.csv", index=False)
    days = pd.date_range("2016-07-01", "2017-02-28")
    lg = []
    for i in range(n_customers):
        act = 1 / (1 + np.exp(risk[i]))
        on = rng.random(len(days)) < 0.6 * act
        k = int(on.sum())
        if k:
            lg.append(pd.DataFrame({"msno": ids[i], "date": days[on].strftime("%Y%m%d").astype(int),
                                    "num_25": rng.integers(0, 10, k), "num_50": rng.integers(0, 3, k),
                                    "num_75": rng.integers(0, 3, k), "num_985": rng.integers(0, 3, k),
                                    "num_100": rng.integers(0, 40, k), "num_unq": rng.integers(1, 40, k),
                                    "total_secs": rng.uniform(0, 20000, k)}))
    pd.concat(lg).to_csv(ds / "user_logs.csv", index=False)
    # decoy: Music Recommendation challenge
    mr = lay["input_root"] / "kkbox-music-recommendation-challenge"
    mr.mkdir()
    pd.DataFrame({"msno": ids[:50], "song_id": "s", "source_system_tab": "x", "source_screen_name": "y",
                  "source_type": "z", "target": 1}).to_csv(mr / "train.csv", index=False)
    pd.DataFrame({"song_id": ["s"], "song_length": [1]}).to_csv(mr / "songs.csv", index=False)
    pd.DataFrame({"msno": ids[:50], "date": 20170101}).to_csv(mr / "transactions.csv", index=False)
    # stale artefacts inside the work directory that must never be read
    lay["work_root"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"msno": ids[:50]}).to_csv(lay["work_root"] / "train.csv", index=False)
    stale = lay["work_root"] / "extract" / "stale_without_manifest"
    stale.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"msno": ids[:50]}).to_csv(stale / "train.csv", index=False)
    info = dict(variant=variant, n_customers=n_customers, n_tx=len(tx), n_feb=len(feb), n_mar=len(mar),
                n_no_history=int(no_hist.sum()), used_7z=use_7z)
    lay["info"].write_text(json.dumps(info, indent=2))
    return info


def fixture_overrides(base: Path, variant: str) -> dict:
    lay = fixture_layout(base, variant)
    return dict(input_root=str(lay["input_root"]), work_root=str(lay["work_root"]), runs_root=str(lay["runs_root"]),
                fixture_truth=str(lay["truth"]), fixture_info=str(lay["info"]))
