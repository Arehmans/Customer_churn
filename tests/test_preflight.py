"""File discovery, extraction manifests, label validation."""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from kkchurn.preflight import PreflightError, discover, extract_7z, read_and_check_labels, resolve_sources

TX_HDR = ("msno,payment_method_id,payment_plan_days,plan_list_price,actual_amount_paid,is_auto_renew,"
          "transaction_date,membership_expire_date,is_cancel\n")


def _churn_ds(root: Path, name="kkbox-churn-prediction-challenge"):
    ds = root / name
    ds.mkdir(parents=True)
    (ds / "train.csv").write_text("msno,is_churn\na,0\nb,1\n")
    (ds / "train_v2.csv").write_text("msno,is_churn\na,1\nc,0\n")
    (ds / "transactions.csv").write_text(TX_HDR + "a,41,30,149,149,1,20170105,20170204,0\n")
    return ds


def test_music_recommendation_decoy_rejected(tmp_path):
    _churn_ds(tmp_path)
    mr = tmp_path / "kkbox-music-recommendation-challenge"
    mr.mkdir()
    (mr / "train.csv").write_text("msno,song_id,source_system_tab,target\na,s,x,1\n")
    (mr / "train_v2.csv").write_text("msno,is_churn\na,1\n")
    (mr / "transactions.csv").write_text(TX_HDR)
    (mr / "songs.csv").write_text("song_id\ns\n")
    root, chosen, report = discover(tmp_path, [])
    assert root.name == "kkbox-churn-prediction-challenge"
    assert any("music-recommendation" in r for r in report)


def test_only_music_rec_dataset_fails(tmp_path):
    mr = tmp_path / "kkbox-music-recommendation-challenge"
    mr.mkdir()
    (mr / "train.csv").write_text("msno,song_id,target\na,s,1\n")
    (mr / "songs.csv").write_text("song_id\ns\n")
    with pytest.raises(PreflightError):
        discover(tmp_path, [])


def test_excluded_work_dir_never_searched(tmp_path):
    work = tmp_path / "_work"
    _churn_ds(work)                       # complete-looking dataset but inside the work dir
    with pytest.raises(PreflightError):
        discover(tmp_path, [work])


def test_missing_required_file(tmp_path):
    ds = _churn_ds(tmp_path)
    (ds / "train_v2.csv").unlink()
    with pytest.raises(PreflightError):
        discover(tmp_path, [])


def test_two_candidate_roots_is_ambiguous_unless_overridden(tmp_path):
    a = _churn_ds(tmp_path, "copy1")
    _churn_ds(tmp_path, "copy2")
    with pytest.raises(PreflightError):
        discover(tmp_path, [])
    root, _, _ = discover(tmp_path, [], root_override=a)
    assert root.name == "copy1"


def test_stale_label_file_without_is_churn_refused(tmp_path):
    ds = _churn_ds(tmp_path)
    (ds / "train.csv").write_text("msno\na\nb\n")
    with pytest.raises(PreflightError):
        resolve_sources(tmp_path, [], tmp_path / "_x")


@pytest.mark.parametrize("txt", ["msno\na\n", "msno,is_churn\na,0\na,1\n", "msno,is_churn\na,0\nb,2\n",
                                 "msno,is_churn\na,0\n,1\n"])
def test_label_validation_rejects(tmp_path, txt):
    p = tmp_path / "l.csv"
    p.write_text(txt)
    with pytest.raises(PreflightError):
        read_and_check_labels(p)


def test_label_validation_accepts(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("msno,is_churn,extra\na,0,x\nb,1,y\n")
    df = read_and_check_labels(p)
    assert df.columns == ["msno", "is_churn"] and df.height == 2


def test_7z_extraction_manifest_reuse_and_invalidation(tmp_path):
    py7zr = pytest.importorskip("py7zr")
    src = tmp_path / "in"
    src.mkdir()
    csv = src / "train.csv"
    csv.write_text("msno,is_churn\na,0\n")
    arc = src / "train.csv.7z"
    with py7zr.SevenZipFile(arc, "w") as z:
        z.write(csv, arcname="train.csv")
    csv.unlink()
    cand = dict(name="train.csv", path=arc, kind="7z", size=arc.stat().st_size, mtime=arc.stat().st_mtime)
    out = tmp_path / "extract"
    t1 = extract_7z(cand, out)
    assert t1.read_text().startswith("msno,is_churn")
    m = json.loads((t1.parent / "MANIFEST.json").read_text()) if (t1.parent / "MANIFEST.json").exists() else \
        json.loads(next(out.rglob("MANIFEST.json")).read_text())
    assert m["source"] == str(arc.resolve())
    # reuse: same file -> same target, no re-extraction (mtime of target unchanged)
    mt = t1.stat().st_mtime_ns
    t2 = extract_7z(cand, out)
    assert t2 == t1 and t2.stat().st_mtime_ns == mt
    # a different archive (different mtime) gets its own folder
    os.utime(arc, (arc.stat().st_atime, arc.stat().st_mtime + 100))
    cand2 = dict(cand, mtime=arc.stat().st_mtime)
    t3 = extract_7z(cand2, out)
    assert t3.parent != t1.parent
