"""user_logs (daily listening) and members features, memory-bounded.

user_logs.csv (~30 GB, ~400M rows) is streamed in CSV blocks with pyarrow, restricted to cohort customers and to a
date window before the cutoffs, and hash-partitioned into Parquet buckets (same hash as the transactions). Features are
then aggregated bucket by bucket with eager Polars. Only rows with date <= cutoff are used.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .config import epoch_days, yyyymmdd
from .logutil import log
from .transactions import Hasher

LOG_COLS = ["msno", "date", "num_25", "num_50", "num_75", "num_985", "num_100", "num_unq", "total_secs"]
LOG_SCHEMA = {"msno": pa.string(), "date": pa.int32(), "num_25": pa.int32(), "num_50": pa.int32(),
              "num_75": pa.int32(), "num_985": pa.int32(), "num_100": pa.int32(), "num_unq": pa.int32(),
              "total_secs": pa.float64()}
ARROW_LOG_SCHEMA = pa.schema([(k, v) for k, v in LOG_SCHEMA.items()])
WINDOWS = (7, 14, 30, 90)
LOOKBACK_DAYS = 180


def convert_user_logs(csv_path: Path, out: Path, hasher: Hasher, keep_ids: pl.Series, min_date: int, max_date: int,
                      block_bytes: int = 64 << 20) -> dict:
    keep_hash = hashlib_of_ids(keep_ids)
    sig = dict(csv_path=str(csv_path), csv_size=Path(csv_path).stat().st_size, n_buckets=hasher.n_buckets,
               bucket_seed=hasher.bucket_seed, sample_fraction=hasher.sample_fraction, min_date=min_date,
               max_date=max_date, keep_ids_digest=keep_hash, polars=pl.__version__)
    man = out / "MANIFEST.json"
    if man.exists():
        m = json.loads(man.read_text())
        if m.get("signature") == sig and all((out / f"b{b:03d}.parquet").exists() for b in range(hasher.n_buckets)):
            log(f"reusing user_logs buckets in {out}")
            return m["stats"]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    keep = pa.array(keep_ids.unique().to_list(), type=pa.string())
    reader = pacsv.open_csv(csv_path, read_options=pacsv.ReadOptions(block_size=block_bytes),
                            convert_options=pacsv.ConvertOptions(column_types=LOG_SCHEMA, include_columns=LOG_COLS))
    writers = {b: pq.ParquetWriter(out / f"b{b:03d}.parquet", ARROW_LOG_SCHEMA) for b in range(hasher.n_buckets)}
    st = dict(rows_read=0, rows_kept=0, min_date=None, max_date=None, min_date_kept=None, max_date_kept=None)
    import pyarrow.compute as pc
    try:
        for i, batch in enumerate(reader):
            tbl = pa.Table.from_batches([batch]).select(LOG_COLS).cast(ARROW_LOG_SCHEMA)
            st["rows_read"] += tbl.num_rows
            dmin, dmax = pc.min(tbl["date"]).as_py(), pc.max(tbl["date"]).as_py()
            st["min_date"] = dmin if st["min_date"] is None else min(st["min_date"], dmin)
            st["max_date"] = dmax if st["max_date"] is None else max(st["max_date"], dmax)
            mask = pc.and_(pc.and_(pc.greater_equal(tbl["date"], min_date), pc.less_equal(tbl["date"], max_date)),
                           pc.is_in(tbl["msno"], value_set=keep))
            tbl = tbl.filter(mask)
            st["rows_kept"] += tbl.num_rows
            if i % 50 == 0:
                log(f"  user_logs block {i}: read {st['rows_read']:,} kept {st['rows_kept']:,}")
            if tbl.num_rows == 0:
                continue
            st["min_date_kept"] = min(st["min_date_kept"] or 99999999, pc.min(tbl["date"]).as_py())
            st["max_date_kept"] = max(st["max_date_kept"] or 0, pc.max(tbl["date"]).as_py())
            b = hasher.bucket_of(pl.from_arrow(tbl.column("msno")))
            order = np.argsort(b, kind="stable")
            cuts = np.flatnonzero(np.diff(b[order])) + 1
            for chunk in np.split(order, cuts):
                writers[int(b[chunk[0]])].write_table(tbl.take(pa.array(chunk)))
    finally:
        for w in writers.values():
            w.close()
    man.write_text(json.dumps({"signature": sig, "stats": st}, indent=2))
    return st


def hashlib_of_ids(ids: pl.Series) -> str:
    import hashlib
    return hashlib.sha1("\n".join(sorted(ids.unique().to_list())).encode()).hexdigest()


def _days(col):
    return pl.col(col).cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False).cast(pl.Int32)


def log_features_for_cutoff(lg: pl.DataFrame, cutoff: dt.date) -> pl.DataFrame:
    """Calendar-window listening features (windows ending at the cutoff)."""
    c = epoch_days(cutoff)
    t = lg.with_columns(d=_days("date")).filter(pl.col("d").is_not_null() & (pl.col("d") <= c)
                                                 & (pl.col("d") > c - LOOKBACK_DAYS))
    t = t.with_columns(rel=(pl.lit(c) - pl.col("d")).cast(pl.Int32),
                       secs=pl.col("total_secs").clip(0, 86400),
                       plays=(pl.col("num_25") + pl.col("num_50") + pl.col("num_75") + pl.col("num_985")
                              + pl.col("num_100")).cast(pl.Float64))
    aggs = [pl.col("rel").min().alias("ul_days_since_last_listen"), pl.col("d").n_unique().alias("ul_active_days_180")]
    for w in WINDOWS:
        m = pl.col("rel") < w
        aggs += [m.sum().alias(f"ul_active_days_{w}d"),
                 pl.col("secs").filter(m).sum().alias(f"ul_secs_{w}d"),
                 pl.col("num_unq").filter(m).sum().cast(pl.Float64).alias(f"ul_unq_{w}d"),
                 pl.col("plays").filter(m).sum().alias(f"ul_plays_{w}d")]
    m30 = pl.col("rel") < 30
    aggs += [(pl.col("num_100").filter(m30).sum() / pl.col("plays").filter(m30).sum()).alias("ul_complete_share_30d"),
             (pl.col("num_25").filter(m30).sum() / pl.col("plays").filter(m30).sum()).alias("ul_skip_share_30d")]
    f = t.group_by("msno").agg(aggs).with_columns(
        ul_secs_trend_7_vs_30=pl.col("ul_secs_7d") / (pl.col("ul_secs_30d") / 30 * 7 + 1),
        ul_active_trend_7_vs_30=pl.col("ul_active_days_7d") / (pl.col("ul_active_days_30d") / 30 * 7 + 1e-9),
        ul_secs_trend_30_vs_90=pl.col("ul_secs_30d") / (pl.col("ul_secs_90d") / 3 + 1))
    return f


def member_features(members_csv: Path, cutoff: dt.date) -> pl.DataFrame:
    """members_v3 is a single snapshot released with the v2 data. Only static attributes and tenure are used;
    registration dates after the cutoff are set to null (tenure unknown at the cutoff)."""
    m = pl.read_csv(members_csv, schema_overrides={"msno": pl.Utf8, "gender": pl.Utf8}, infer_schema_length=100000)
    c = epoch_days(cutoff)
    reg = _days("registration_init_time")
    m = m.with_columns(reg_d=reg).with_columns(
        mb_city=pl.col("city").cast(pl.Float64),
        mb_age=pl.when((pl.col("bd") >= 10) & (pl.col("bd") <= 80)).then(pl.col("bd")).otherwise(None).cast(pl.Float64),
        mb_gender=pl.when(pl.col("gender") == "male").then(1.0).when(pl.col("gender") == "female").then(0.0).otherwise(None),
        mb_registered_via=pl.col("registered_via").cast(pl.Float64),
        mb_tenure_days=pl.when(pl.col("reg_d") <= c).then(pl.lit(c) - pl.col("reg_d")).otherwise(None).cast(pl.Float64),
    )
    m = m.select("msno", "mb_city", "mb_age", "mb_gender", "mb_registered_via", "mb_tenure_days")
    return m.unique("msno", keep="first")


def build_log_snapshot(cutoff: dt.date, bucket_dir: Path, n_buckets: int, out_path: Path) -> Path:
    parts = [log_features_for_cutoff(pl.read_parquet(bucket_dir / f"b{b:03d}.parquet"), cutoff) for b in range(n_buckets)]
    snap = pl.concat(parts).sort("msno")
    assert snap["msno"].n_unique() == snap.height
    assert snap.height == 0 or int(snap["ul_days_since_last_listen"].min()) >= 0
    snap.write_parquet(out_path)
    log(f"user_logs snapshot {cutoff}: {snap.height:,} customers with listening in the last {LOOKBACK_DAYS} days")
    return out_path


def log_window(feb_cut: dt.date, mar_cut: dt.date):
    return yyyymmdd(feb_cut - dt.timedelta(days=LOOKBACK_DAYS + 5)), yyyymmdd(mar_cut)
