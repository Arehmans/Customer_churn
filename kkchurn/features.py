"""Feature snapshots at a cutoff, official-label cohorts (left join), month overlap."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from .config import EPOCH, epoch_days
from .logutil import log
from .transactions import date_int_to_days, load_bucket

# columns used internally by the snapshot builder; never model inputs
_INTERNAL = ["last_expire", "max_expire", "max_tdate_used"]


def features_for_cutoff(tx: pl.DataFrame, cutoff: dt.date) -> pl.DataFrame:
    """Aggregate one bucket of transactions using only rows with transaction_date <= cutoff.

    Expiry dates are taken as *recorded* on or before the cutoff; placeholder dates before 2004 are set to null."""
    c = epoch_days(cutoff)
    t = tx.with_columns(
        tdate=date_int_to_days("transaction_date"),
        edate=pl.when(pl.col("membership_expire_date") >= 20040101)
        .then(date_int_to_days("membership_expire_date")).otherwise(None),
    ).filter(pl.col("tdate").is_not_null() & (pl.col("tdate") <= c))
    t = t.with_columns(rel=(pl.lit(c) - pl.col("tdate")).cast(pl.Int32),
                       disc=(pl.col("plan_list_price") - pl.col("actual_amount_paid")).cast(pl.Float64))
    order = ["tdate", "edate", "rid"]

    def last(col):
        return pl.col(col).sort_by(order, nulls_last=True).last()

    def win(d):
        return pl.col("rel") < d

    f = t.group_by("msno").agg(
        n_txn=pl.len(),
        n_txn_30d=win(30).sum(), n_txn_90d=win(90).sum(), n_txn_180d=win(180).sum(), n_txn_365d=win(365).sum(),
        n_txn_days=pl.col("tdate").n_unique(),
        n_cancel=pl.col("is_cancel").cast(pl.Int32).sum(),
        n_cancel_90d=(win(90) & (pl.col("is_cancel") == 1)).sum(),
        n_cancel_365d=(win(365) & (pl.col("is_cancel") == 1)).sum(),
        cancel_rate=pl.col("is_cancel").cast(pl.Float64).mean(),
        auto_renew_rate=pl.col("is_auto_renew").cast(pl.Float64).mean(),
        n_auto_renew_off_365d=(win(365) & (pl.col("is_auto_renew") == 0)).sum(),
        paid_sum=pl.col("actual_amount_paid").cast(pl.Float64).sum(),
        paid_mean=pl.col("actual_amount_paid").cast(pl.Float64).mean(),
        paid_max=pl.col("actual_amount_paid").max(),
        paid_sum_365d=pl.col("actual_amount_paid").cast(pl.Float64).filter(win(365)).sum(),
        list_price_mean=pl.col("plan_list_price").cast(pl.Float64).mean(),
        discount_mean=pl.col("disc").mean(),
        share_discounted=(pl.col("disc") > 0).cast(pl.Float64).mean(),
        share_zero_paid=(pl.col("actual_amount_paid") == 0).cast(pl.Float64).mean(),
        plan_days_sum=pl.col("payment_plan_days").cast(pl.Float64).sum(),
        plan_days_mean=pl.col("payment_plan_days").cast(pl.Float64).mean(),
        n_payment_methods=pl.col("payment_method_id").n_unique(),
        days_since_last_txn=pl.col("rel").min(),
        days_since_first_txn=pl.col("rel").max(),
        days_since_last_cancel=pl.col("rel").filter(pl.col("is_cancel") == 1).min(),
        last_payment_method_id=last("payment_method_id"),
        last_plan_days=last("payment_plan_days"),
        last_list_price=last("plan_list_price"),
        last_paid=last("actual_amount_paid"),
        last_is_auto_renew=last("is_auto_renew"),
        last_is_cancel=last("is_cancel"),
        last_expire=last("edate"),
        max_expire=pl.col("edate").max(),
        max_tdate_used=pl.col("tdate").max(),
    ).with_columns(
        days_to_last_recorded_expiry=(pl.col("last_expire") - c),
        days_to_max_recorded_expiry=(pl.col("max_expire") - c),
    )
    return f


def build_snapshot(cutoff: dt.date, bucket_dir: Path, n_buckets: int, use_v2: bool, feat_dir: Path) -> tuple:
    path = feat_dir / f"features_cutoff_{cutoff.isoformat()}.parquet"
    parts, max_used = [], None
    for b in range(n_buckets):
        fb = features_for_cutoff(load_bucket(bucket_dir, b, use_v2), cutoff)
        if fb.height:
            m = int(fb["max_tdate_used"].max())
            max_used = m if max_used is None else max(max_used, m)
        parts.append(fb.drop(_INTERNAL))
    snap = pl.concat(parts).sort("msno")
    assert snap["msno"].n_unique() == snap.height, "duplicate msno across buckets"
    assert max_used is None or max_used <= epoch_days(cutoff), "post-cutoff transaction used"
    snap.write_parquet(path)
    latest = str(EPOCH + dt.timedelta(days=max_used)) if max_used is not None else None
    log(f"snapshot {cutoff}: {snap.height:,} customers with history, latest transaction used {latest} -> {path}")
    return path, latest


def build_cohort(labels: pl.DataFrame, snap_path: Path, tag: str) -> pl.DataFrame:
    feats = pl.read_parquet(snap_path)
    df = labels.join(feats, on="msno", how="left")
    assert df.height == labels.height and df["msno"].n_unique() == labels.height, "left join changed cohort size"
    df = df.with_columns(has_txn_history=pl.col("n_txn").is_not_null().cast(pl.Int8))
    log(f"{tag} cohort: {df.height:,} official IDs, {int((df['has_txn_history'] == 0).sum()):,} without any "
        f"transaction on or before the cutoff (kept, features null)")
    return df


def id_in(df: pl.DataFrame, other: pl.DataFrame, name: str) -> pl.DataFrame:
    """Membership flag via a left join (version-robust, no is_in)."""
    flag = other.select("msno").unique().with_columns(pl.lit(1, dtype=pl.Int8).alias(name))
    out = df.join(flag, on="msno", how="left").with_columns(pl.col(name).fill_null(0).cast(pl.Int8))
    assert out.height == df.height
    return out


def month_overlap(feb: pl.DataFrame, mar: pl.DataFrame) -> dict:
    """mar must already carry returning_id."""
    n_both = int(mar["returning_id"].sum())
    ret = mar.filter(pl.col("returning_id") == 1)
    new = mar.filter(pl.col("returning_id") == 0)
    return dict(feb_ids=feb.height, mar_ids=mar.height, ids_in_both=n_both,
                share_of_mar_returning=n_both / mar.height if mar.height else None,
                share_of_feb_in_mar=n_both / feb.height if feb.height else None,
                mar_unseen_ids=mar.height - n_both,
                mar_prevalence_returning=float(ret["is_churn"].mean()) if ret.height else None,
                mar_prevalence_unseen=float(new["is_churn"].mean()) if new.height else None,
                feb_churners_in_mar=int(id_in(feb.filter(pl.col("is_churn") == 1), mar, "_in")["_in"].sum()))
