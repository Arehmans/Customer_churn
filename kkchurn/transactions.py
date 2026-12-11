"""Memory-bounded transactions: block-streamed CSV -> hash-partitioned Parquet buckets; v2 coverage decision.

Each CSV is read in ~64 MB blocks with pyarrow.csv.open_csv; every block is split by hash(msno) % n_buckets and
appended to one Parquet file per bucket. Later steps load one bucket at a time with *eager* Polars, so peak memory
is about one bucket. The Polars streaming engine (collect(streaming=True)) is not used anywhere.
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

from .config import ymd_to_date, yyyymmdd
from .logutil import log
from .preflight import TX_COLS, PreflightError

TX_SCHEMA = {"msno": pa.string(), "payment_method_id": pa.int32(), "payment_plan_days": pa.int32(),
             "plan_list_price": pa.int32(), "actual_amount_paid": pa.int32(), "is_auto_renew": pa.int8(),
             "transaction_date": pa.int32(), "membership_expire_date": pa.int32(), "is_cancel": pa.int8()}
ARROW_TX_SCHEMA = pa.schema([(k, v) for k, v in TX_SCHEMA.items()])


class Hasher:
    """Deterministic customer-level hashing for the smoke sample and the bucketing."""

    def __init__(self, sample_fraction: float, sample_seed: int, n_buckets: int, bucket_seed: int):
        self.sample_fraction, self.sample_seed = sample_fraction, sample_seed
        self.n_buckets, self.bucket_seed = n_buckets, bucket_seed

    def sample_mask(self, msno: pl.Series) -> np.ndarray:
        if self.sample_fraction >= 1.0:
            return np.ones(len(msno), dtype=bool)
        h = msno.cast(pl.Utf8).hash(seed=self.sample_seed) % 1_000_000
        return (h < int(self.sample_fraction * 1_000_000)).to_numpy()

    def bucket_of(self, msno: pl.Series) -> np.ndarray:
        return (msno.cast(pl.Utf8).hash(seed=self.bucket_seed) % self.n_buckets).to_numpy()


def date_int_to_days(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False).cast(pl.Int32)


def convert_transactions(src: dict, out: Path, hasher: Hasher, block_bytes: int) -> dict:
    sig = dict(csv_path=src["csv_path"], source_path=src["source_path"], source_size=src["source_size_bytes"],
               source_mtime=src["source_mtime"], csv_size=Path(src["csv_path"]).stat().st_size,
               n_buckets=hasher.n_buckets, bucket_seed=hasher.bucket_seed, sample_fraction=hasher.sample_fraction,
               sample_seed=hasher.sample_seed, polars=pl.__version__)
    man = out / "MANIFEST.json"
    if man.exists():
        m = json.loads(man.read_text())
        if m.get("signature") == sig and all((out / f"b{b:03d}.parquet").exists() for b in range(hasher.n_buckets)):
            log(f"reusing Parquet buckets in {out} (signature matches)")
            return m["stats"]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    reader = pacsv.open_csv(src["csv_path"], read_options=pacsv.ReadOptions(block_size=block_bytes),
                            convert_options=pacsv.ConvertOptions(column_types=TX_SCHEMA, include_columns=TX_COLS))
    writers = {b: pq.ParquetWriter(out / f"b{b:03d}.parquet", ARROW_TX_SCHEMA) for b in range(hasher.n_buckets)}
    st = dict(rows_read=0, rows_kept=0, n_bad_txn_date=0, min_txn_date=None, max_txn_date=None,
              min_expire_date=None, max_expire_date=None)

    def _upd(k, v, f):
        if v is not None:
            st[k] = v if st[k] is None else f(st[k], v)

    try:
        for i, batch in enumerate(reader):
            tbl = pa.Table.from_batches([batch]).select(TX_COLS).cast(ARROW_TX_SCHEMA)
            st["rows_read"] += tbl.num_rows
            msno = pl.from_arrow(tbl.column("msno"))
            if hasher.sample_fraction < 1.0:
                tbl = tbl.filter(pa.array(hasher.sample_mask(msno)))
                msno = pl.from_arrow(tbl.column("msno"))
            st["rows_kept"] += tbl.num_rows
            if i % 20 == 0:
                log(f"  block {i}: rows read so far {st['rows_read']:,}")
            if tbl.num_rows == 0:
                continue
            d = pl.from_arrow(tbl.select(["transaction_date", "membership_expire_date"])).with_columns(
                td=date_int_to_days("transaction_date"))
            st["n_bad_txn_date"] += int(d["td"].null_count())
            good = d.filter(pl.col("td").is_not_null())
            if good.height:
                _upd("min_txn_date", int(good["transaction_date"].min()), min)
                _upd("max_txn_date", int(good["transaction_date"].max()), max)
            _upd("min_expire_date", int(d["membership_expire_date"].min()), min)
            _upd("max_expire_date", int(d["membership_expire_date"].max()), max)
            b = hasher.bucket_of(msno)
            order = np.argsort(b, kind="stable")
            cuts = np.flatnonzero(np.diff(b[order])) + 1
            for chunk in np.split(order, cuts):
                writers[int(b[chunk[0]])].write_table(tbl.take(pa.array(chunk)))
    finally:
        for w in writers.values():
            w.close()
    man.write_text(json.dumps({"signature": sig, "stats": st}, indent=2))
    return st


def v2_overlap_diagnostics(bucket_dir: Path, n_buckets: int, tx_stats: dict, need_cut: int) -> dict:
    """Exact-row overlap between v1 and v2, restricted to v2 rows dated <= the March cutoff."""
    s1, s2 = tx_stats["transactions.csv"], tx_stats["transactions_v2.csv"]
    lo, hi = max(s1["min_txn_date"], s2["min_txn_date"]), min(s1["max_txn_date"], s2["max_txn_date"])
    res = dict(v2_min_txn_date=s2["min_txn_date"], v2_max_txn_date=s2["max_txn_date"],
               date_range_overlap=[lo, hi] if lo <= hi else None,
               v2_rows_le_mar_cutoff=0, v2_rows_le_mar_cutoff_exact_dup_of_v1=0, v2_rows_le_mar_cutoff_new=0,
               v2_new_rows_same_msno_and_date_as_v1=0, v2_msno_total=0, v2_msno_also_in_v1=0)
    for b in range(n_buckets):
        a = pl.read_parquet(bucket_dir / "transactions" / f"b{b:03d}.parquet")
        c_all = pl.read_parquet(bucket_dir / "transactions_v2" / f"b{b:03d}.parquet")
        ids2 = c_all.select("msno").unique()
        res["v2_msno_total"] += ids2.height
        res["v2_msno_also_in_v1"] += ids2.join(a.select("msno").unique(), on="msno", how="semi").height
        c = c_all.filter(pl.col("transaction_date") <= need_cut)
        res["v2_rows_le_mar_cutoff"] += c.height
        new = c.join(a, on=TX_COLS, how="anti", nulls_equal=True)
        res["v2_rows_le_mar_cutoff_new"] += new.height
        res["v2_rows_le_mar_cutoff_exact_dup_of_v1"] += c.height - new.height
        res["v2_new_rows_same_msno_and_date_as_v1"] += new.join(
            a.select("msno", "transaction_date").unique(), on=["msno", "transaction_date"], how="semi").height
    return res


def decide_v2(tx_stats: dict, feb_cutoff: dt.date, mar_cutoff: dt.date, mode: str, bucket_dir: Path,
              n_buckets: int) -> dict:
    need_cut = yyyymmdd(max(feb_cutoff, mar_cutoff))
    v1_max = tx_stats["transactions.csv"]["max_txn_date"]
    dec = dict(transactions_csv_max_txn_date=v1_max, required_through=need_cut,
               transactions_csv_covers_cutoffs=bool(v1_max is not None and v1_max >= need_cut),
               transactions_csv_covers_feb_cutoff=bool(v1_max is not None and v1_max >= yyyymmdd(feb_cutoff)),
               transactions_v2_present="transactions_v2.csv" in tx_stats, mode=mode)
    if dec["transactions_v2_present"]:
        dec.update(v2_overlap_diagnostics(bucket_dir, n_buckets, tx_stats, need_cut))
    if mode == "always":
        use = True
    elif mode == "never":
        use = False
    else:
        use = not dec["transactions_csv_covers_cutoffs"]
    if use and not dec["transactions_v2_present"]:
        raise PreflightError(f"transactions.csv ends {v1_max} < {need_cut} and transactions_v2.csv is not present")
    if not use and not dec["transactions_csv_covers_cutoffs"]:
        raise PreflightError(f"transactions.csv ends {v1_max} < {need_cut}; it does not cover the March cutoff")
    if use:
        gap_ok = ymd_to_date(dec["v2_min_txn_date"]) <= ymd_to_date(v1_max) + dt.timedelta(days=1)
        dec["v2_contiguous_with_v1"] = bool(gap_ok)
        if not gap_ok:
            raise PreflightError(f"date gap between transactions.csv (ends {v1_max}) and transactions_v2.csv "
                                 f"(starts {dec['v2_min_txn_date']})")
    dec["use_transactions_v2"] = use
    dec["combine_rule"] = ("v1 rows + v2 rows that are not exact duplicates of a v1 row (anti-join on all columns)"
                           if use else "transactions.csv only")
    return dec


def load_bucket(bucket_dir: Path, b: int, use_v2: bool) -> pl.DataFrame:
    a = pl.read_parquet(bucket_dir / "transactions" / f"b{b:03d}.parquet")
    if use_v2:
        c = pl.read_parquet(bucket_dir / "transactions_v2" / f"b{b:03d}.parquet")
        a = pl.concat([a, c.join(a, on=TX_COLS, how="anti", nulls_equal=True)])
    return a.with_row_index("rid")
