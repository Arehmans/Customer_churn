"""Feature cutoffs on a tiny hand-written transaction table with known answers."""
import datetime as dt

import polars as pl

from kkchurn.features import build_cohort, features_for_cutoff, id_in

FEB = dt.date(2017, 1, 31)
MAR = dt.date(2017, 2, 28)


def _tx():
    rows = [
        # msno, pm, plan, list, paid, auto, tdate, expire, cancel
        ("a", 41, 30, 149, 149, 1, 20161201, 20170101, 0),
        ("a", 41, 30, 149, 149, 1, 20170101, 20170131, 0),
        ("a", 41, 30, 149, 0, 0, 20170115, 20170115, 1),     # cancel
        ("a", 41, 30, 5555, 149, 1, 20170201, 20170303, 0),  # after Feb cutoff, before Mar cutoff
        ("a", 41, 30, 7777, 149, 1, 20170301, 20170331, 0),  # after Mar cutoff
        ("b", 38, 7, 35, 35, 0, 20170131, 19700101, 0),      # on the cutoff day, placeholder expiry
        ("c", 39, 30, 7777, 149, 1, 20170305, 20170405, 0),  # only post-cutoff rows
    ]
    cols = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid",
            "is_auto_renew", "transaction_date", "membership_expire_date", "is_cancel"]
    return pl.DataFrame(rows, schema=cols, orient="row").with_row_index("rid")


def test_february_cutoff_values():
    f = {r["msno"]: r for r in features_for_cutoff(_tx(), FEB).to_dicts()}
    assert set(f) == {"a", "b"}                         # c has no history through Jan 31
    a = f["a"]
    assert a["n_txn"] == 3 and a["n_cancel"] == 1
    assert a["days_since_last_txn"] == 16                # last txn 2017-01-15
    assert a["days_since_first_txn"] == 61               # 2016-12-01
    assert a["n_txn_30d"] == 1                           # 01-01 is 30 days before -> excluded; only 01-15
    assert a["last_is_cancel"] == 1 and a["last_is_auto_renew"] == 0
    assert a["days_to_last_recorded_expiry"] == -16      # cancel row expiry 2017-01-15
    assert a["days_to_max_recorded_expiry"] == 0         # 2017-01-31
    assert a["paid_sum"] == 298 and a["last_list_price"] == 149
    b = f["b"]
    assert b["days_since_last_txn"] == 0 and b["days_to_last_recorded_expiry"] is None


def test_march_cutoff_excludes_post_cutoff_rows():
    f = {r["msno"]: r for r in features_for_cutoff(_tx(), MAR).to_dicts()}
    assert set(f) == {"a", "b"}
    a = f["a"]
    assert a["n_txn"] == 4 and a["last_list_price"] == 5555 and a["list_price_mean"] < 7777
    assert a["days_since_last_txn"] == 27                # 2017-02-01
    assert a["days_to_last_recorded_expiry"] == 3        # 2017-03-03


def test_left_join_keeps_ids_without_history(tmp_path):
    snap = features_for_cutoff(_tx(), FEB).drop(["last_expire", "max_expire", "max_tdate_used"])
    p = tmp_path / "s.parquet"
    snap.write_parquet(p)
    labels = pl.DataFrame({"msno": ["a", "b", "c", "z"], "is_churn": [0, 1, 0, 1]}).with_columns(pl.col("is_churn").cast(pl.Int8))
    co = build_cohort(labels, p, "t")
    assert co.height == 4
    assert co.filter(pl.col("has_txn_history") == 0)["msno"].sort().to_list() == ["c", "z"]
    m = id_in(co, labels.filter(pl.col("msno") != "z"), "ret")
    assert m.sort("msno")["ret"].to_list() == [1, 1, 1, 0]
