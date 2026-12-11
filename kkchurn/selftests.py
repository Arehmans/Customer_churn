"""In-run self-tests. Data-independent checks run on every run; fixture runs also check against an independent
pandas reference built from the fixture's ground-truth transactions."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .logutil import log
from .preflight import PreflightError, read_and_check_labels

REF_COLS = ["n_txn", "n_txn_30d", "n_cancel", "paid_sum", "days_since_last_txn", "auto_renew_rate",
            "last_list_price", "last_is_auto_renew", "days_to_last_recorded_expiry"]


def pandas_reference(truth_csv: Path, cutoff: dt.date, keep_mask_fn=None) -> pd.DataFrame:
    """Independent pandas implementation of a subset of the snapshot features."""
    truth = pd.read_csv(truth_csv)
    if keep_mask_fn is not None:
        truth = truth[keep_mask_fn(pl.Series(truth["msno"].astype(str).tolist()))]
    truth["td"] = pd.to_datetime(truth["transaction_date"].astype(str), format="%Y%m%d")
    ed = truth["membership_expire_date"].where(truth["membership_expire_date"] >= 20040101)
    truth["ed"] = pd.to_datetime(ed.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    truth["order"] = np.arange(len(truth))
    c = pd.Timestamp(cutoff)
    t = truth[truth["td"] <= c].sort_values(["msno", "td", "ed", "order"], na_position="last")
    t = t.assign(rel=(c - t["td"]).dt.days)
    ref = t.groupby("msno").agg(n_txn=("rel", "size"), n_txn_30d=("rel", lambda r: int((r < 30).sum())),
                                n_cancel=("is_cancel", "sum"), paid_sum=("actual_amount_paid", "sum"),
                                days_since_last_txn=("rel", "min"), auto_renew_rate=("is_auto_renew", "mean"),
                                last_list_price=("plan_list_price", "last"),
                                last_is_auto_renew=("is_auto_renew", "last"),
                                last_ed=("ed", lambda x: x.iloc[-1]))
    ref["days_to_last_recorded_expiry"] = (ref["last_ed"] - c).dt.days
    return ref


def compare_snapshot(snap: pl.DataFrame, ref: pd.DataFrame) -> dict:
    got = snap.to_pandas().set_index("msno")
    same_ids = set(ref.index) == set(got.index)
    got = got.reindex(ref.index)
    mism = {k: int((~np.isclose(got[k].astype(float).fillna(-9e9), ref[k].astype(float).fillna(-9e9))).sum())
            for k in REF_COLS}
    return dict(same_ids=same_ids, mismatches=mism)


def run_self_tests(ctx) -> pd.DataFrame:
    cfg, P = ctx.cfg, ctx.paths
    rows = []

    def check(name, cond, detail=""):
        rows.append(dict(test=name, passed=bool(cond), detail=str(detail)))
        log(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

    excl = [r.resolve() for r in P.excluded_roots()]
    check("inputs are never read from work/ or runs/",
          all(not any(Path(s["source_path"]).resolve().is_relative_to(r) for r in excl) for s in ctx.sources.values()))
    check("feature list excludes msno, label and post-hoc columns",
          not {"msno", "is_churn", "returning_id"} & set(ctx.features))
    idx = ctx.idx
    allidx = np.concatenate(list(idx.values()))
    check("February subsets are disjoint and complete",
          len(allidx) == len(ctx.y_feb) and len(np.unique(allidx)) == len(ctx.y_feb))
    check("dev inner split is inside dev",
          set(ctx.dev_tr) | set(ctx.dev_va) == set(idx["dev"]) and not set(ctx.dev_tr) & set(ctx.dev_va))
    check("cohort sizes preserved by left join",
          ctx.feb.height == ctx.feb_labels.height and ctx.mar.height == ctx.mar_labels.height)
    snap_feb, snap_mar = pl.read_parquet(ctx.snap_paths["feb"]), pl.read_parquet(ctx.snap_paths["mar"])
    check("snapshot days_since_last_txn >= 0 (no post-cutoff rows)",
          (snap_feb.height == 0 or int(snap_feb["days_since_last_txn"].min()) >= 0)
          and (snap_mar.height == 0 or int(snap_mar["days_since_last_txn"].min()) >= 0))
    for tag, cut in [("feb", ctx.feb_cut), ("mar", ctx.mar_cut)]:
        latest = ctx.snap_info[tag]["latest_transaction_used"]
        check(f"{tag} snapshot latest transaction used <= cutoff {cut}", latest is None or latest <= str(cut), latest)
    frozen_file = json.loads((P.out_dir / "frozen_choices.json").read_text())
    check("frozen choices on disk match the ones used for March", frozen_file == ctx.frozen)
    if cfg["run_mode"] == "smoke":
        check("smoke sample applied consistently to labels and transactions",
              bool(ctx.hasher.sample_mask(snap_mar["msno"]).all()) and bool(ctx.hasher.sample_mask(ctx.mar["msno"]).all()))

    if cfg["data_source"] == "fixture":
        info = json.loads(Path(cfg["fixture_info"]).read_text())
        variant = info["variant"]
        check("Music Recommendation decoy rejected",
              any("music-recommendation" in r for r in ctx.discovery_report), ctx.discovery_report)
        check("dataset root is the churn fixture", Path(ctx.dataset_root).name == "kkbox-churn-prediction-challenge",
              ctx.dataset_root)
        check("stale extraction folder not reused",
              all("stale_without_manifest" not in s["csv_path"] for s in ctx.sources.values()))
        check("stale train.csv in work dir not used",
              Path(ctx.sources["train.csv"]["csv_path"]).resolve() != (P.work_root / "train.csv").resolve())
        if variant == "A" and info["used_7z"]:
            check("archives used (variant A)", all(s["source_kind"] == "7z" for s in ctx.sources.values()))
        tmp = P.out_dir / "fixture_bad_labels"
        tmp.mkdir(exist_ok=True)
        bad = {"stale_no_is_churn.csv": "msno\na\nb\n", "dup_ids.csv": "msno,is_churn\na,0\na,1\n",
               "non_binary.csv": "msno,is_churn\na,0\nb,2\n"}
        for fn, txt in bad.items():
            (tmp / fn).write_text(txt)
            try:
                read_and_check_labels(tmp / fn)
                ok = False
            except PreflightError:
                ok = True
            check(f"label validation rejects {fn}", ok)
        v2 = ctx.v2
        if variant == "A":
            check("variant A: transactions.csv covers cutoffs, v2 not combined", ctx.use_v2 is False,
                  v2.get("transactions_csv_max_txn_date"))
            check("variant A: v2 duplicate overlap detected, no new pre-cutoff rows",
                  v2.get("v2_rows_le_mar_cutoff_exact_dup_of_v1", 0) > 0 and v2.get("v2_rows_le_mar_cutoff_new") == 0,
                  v2.get("v2_rows_le_mar_cutoff_exact_dup_of_v1"))
        else:
            check("variant B: v1 truncated, v2 combined", ctx.use_v2 is True)
            check("variant B: exact-duplicate overlap removed", v2.get("v2_rows_le_mar_cutoff_exact_dup_of_v1", 0) > 0,
                  v2.get("v2_rows_le_mar_cutoff_exact_dup_of_v1"))
        mask_fn = ctx.hasher.sample_mask if cfg["run_mode"] == "smoke" else None
        for tag, cut, snap, cohort in [("feb", ctx.feb_cut, snap_feb, ctx.feb), ("mar", ctx.mar_cut, snap_mar, ctx.mar)]:
            ref = pandas_reference(Path(cfg["fixture_truth"]), cut, mask_fn)
            cmp = compare_snapshot(snap, ref)
            check(f"{tag} snapshot matches independent pandas reference ({len(ref)} customers)",
                  cmp["same_ids"] and sum(cmp["mismatches"].values()) == 0, cmp["mismatches"])
            sentinel = 5555 if tag == "feb" else 7777
            check(f"{tag} snapshot ignores post-cutoff sentinel rows (plan_list_price {sentinel})",
                  bool((snap["last_list_price"] < sentinel).all()) and bool((snap["list_price_mean"] < sentinel).all()))
            n_nohist = len(set(cohort["msno"].to_list()) - set(ref.index))
            check(f"{tag} cohort keeps IDs without history ({n_nohist})",
                  int((cohort["has_txn_history"] == 0).sum()) == n_nohist and n_nohist > 0)
    return pd.DataFrame(rows)
