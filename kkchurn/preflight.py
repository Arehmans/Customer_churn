"""Data preflight: file discovery, .7z extraction with manifests, schema and label checks."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import polars as pl

from .logutil import log

REQUIRED = ["train.csv", "train_v2.csv", "transactions.csv"]
OPTIONAL = ["transactions_v2.csv"]
LABEL_COLS = {"msno", "is_churn"}
TX_COLS = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid",
           "is_auto_renew", "transaction_date", "membership_expire_date", "is_cancel"]
EXPECTED_COLS = {"train.csv": LABEL_COLS, "train_v2.csv": LABEL_COLS,
                 "transactions.csv": set(TX_COLS), "transactions_v2.csv": set(TX_COLS)}
# KKBox *Music Recommendation* challenge (the wrong, similarly named dataset)
MUSIC_REC_MARKERS = {"song_id", "source_system_tab", "source_screen_name", "source_type", "target"}
MUSIC_REC_FILES = {"songs.csv", "song_extra_info.csv", "songs.csv.7z", "song_extra_info.csv.7z"}


class PreflightError(RuntimeError):
    pass


def read_header(path: Path) -> list:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return [c.strip().strip('"').lstrip("\ufeff") for c in f.readline().strip().split(",")]


def _inside(p: Path, roots) -> bool:
    rp = p.resolve()
    for r in roots:
        try:
            rp.relative_to(Path(r).resolve())
            return True
        except ValueError:
            pass
    return False


def dataset_root_of(path: Path, input_root: Path) -> Path:
    rel = path.relative_to(input_root)
    return input_root / rel.parts[0] if len(rel.parts) > 1 else input_root


def discover(input_root: Path, excluded_roots, root_override=None):
    """Find candidate files under input_root only (skipping work/ and runs/).

    Returns (chosen_root, {logical_name: candidate}, report_lines)."""
    input_root = Path(input_root)
    if not input_root.exists():
        raise PreflightError(f"input root {input_root} does not exist. Run setup_data.py --download first.")
    wanted = set(REQUIRED + OPTIONAL)
    cands, music_roots = [], set()
    for dirpath, dirnames, filenames in os.walk(input_root):
        dp = Path(dirpath)
        if _inside(dp, excluded_roots):
            dirnames[:] = []
            continue
        for fn in filenames:
            p = dp / fn
            if fn in MUSIC_REC_FILES:
                music_roots.add(dataset_root_of(p, input_root))
            base = fn[:-3] if fn.endswith(".7z") else fn
            if base in wanted:
                cands.append(dict(name=base, path=p, kind="7z" if fn.endswith(".7z") else "csv",
                                  size=p.stat().st_size, mtime=p.stat().st_mtime,
                                  root=dataset_root_of(p, input_root)))
    for c in cands:
        if c["kind"] == "csv":
            hdr = set(read_header(c["path"]))
            c["header"] = sorted(hdr)
            if hdr & MUSIC_REC_MARKERS:
                music_roots.add(c["root"])
    report = [f"REJECTED {r}: looks like the KKBox *Music Recommendation* dataset (song_id/target/songs.csv)"
              for r in sorted(music_roots)]
    roots = {}
    for c in cands:
        if c["root"] not in music_roots:
            roots.setdefault(c["root"], []).append(c)
    complete = {r: cs for r, cs in roots.items() if set(REQUIRED) <= {c["name"] for c in cs}}
    if root_override:
        complete = {r: cs for r, cs in complete.items() if Path(r).resolve() == Path(root_override).resolve()}
    if not complete:
        raise PreflightError("No dataset under the input root contains train.csv, train_v2.csv and transactions.csv "
                             "(as .csv or .csv.7z). Download WSDM - KKBox's Churn Prediction Challenge with "
                             "setup_data.py --download.\n" + "\n".join(report))
    if len(complete) > 1:
        raise PreflightError(f"Several candidate dataset roots: {[str(r) for r in complete]}; "
                             "set dataset_root_override in the config")
    root, cs = next(iter(complete.items()))
    chosen = {}
    for name in REQUIRED + OPTIONAL:
        options = [c for c in cs if c["name"] == name]
        if not options:
            continue
        csvs = [c for c in options if c["kind"] == "csv"]
        pick_from = csvs or options
        if len(pick_from) > 1:
            raise PreflightError(f"Ambiguous {name}: {[str(c['path']) for c in pick_from]}")
        chosen[name] = pick_from[0]
    return root, chosen, report


def _sevenzip_cli():
    for exe in ("7z", "7za", "7zr", r"C:\Program Files\7-Zip\7z.exe"):
        w = shutil.which(exe) or (exe if Path(exe).is_file() else None)
        if w:
            return w
    return None


def extract_7z(cand: dict, extract_root: Path) -> Path:
    """Extract into a folder keyed by archive path+size+mtime; reuse only on an exact manifest match."""
    src = Path(cand["path"])
    key = hashlib.sha1(f"{src.resolve()}|{cand['size']}|{cand['mtime']}".encode()).hexdigest()[:16]
    out = Path(extract_root) / f"{cand['name']}_{key}"
    manifest_path = out / "MANIFEST.json"
    want = dict(source=str(src.resolve()), size=cand["size"], mtime=cand["mtime"], member=cand["name"])
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        target = out / m.get("extracted_relpath", "")
        if {k: m.get(k) for k in want} == want and target.is_file() and target.stat().st_size == m.get("extracted_size"):
            log(f"reusing extraction of {src} -> {target} (manifest matches source path, size, mtime)")
            return target
        log(f"manifest mismatch for {out}; re-extracting")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    exe = _sevenzip_cli()
    log(f"extracting {src} ({cand['size'] / 1e6:.1f} MB) with {exe or 'py7zr'}")
    if exe:
        subprocess.run([exe, "x", "-y", f"-o{out}", str(src)], check=True, stdout=subprocess.DEVNULL)
    else:
        import py7zr
        with py7zr.SevenZipFile(src, "r") as z:
            z.extractall(path=out)
    hits = [p for p in out.rglob(cand["name"]) if p.is_file()]
    if len(hits) != 1:
        raise PreflightError(f"{src}: expected exactly one member named {cand['name']}, found {hits}")
    target = hits[0]
    manifest_path.write_text(json.dumps({**want, "extracted_relpath": str(target.relative_to(out)),
                                         "extracted_size": target.stat().st_size}, indent=2))
    return target


def resolve_sources(input_root: Path, excluded_roots, extract_dir: Path, root_override=None):
    root, chosen, report = discover(input_root, excluded_roots, root_override)
    for line in report:
        log(line)
    log(f"dataset root: {root}")
    sources = {}
    for name, c in chosen.items():
        csv_path = c["path"] if c["kind"] == "csv" else extract_7z(c, extract_dir)
        hdr = read_header(Path(csv_path))
        missing = EXPECTED_COLS[name] - set(hdr)
        if missing:
            raise PreflightError(f"{name} at {csv_path} lacks columns {sorted(missing)} (header={hdr}). "
                                 "Stale or wrong-source file; refusing to use it.")
        if set(hdr) & MUSIC_REC_MARKERS:
            raise PreflightError(f"{csv_path} has Music Recommendation columns: {hdr}")
        sources[name] = dict(logical_name=name, source_path=str(c["path"]), source_kind=c["kind"],
                             source_size_bytes=c["size"], source_mtime=c["mtime"], csv_path=str(csv_path), header=hdr)
        log(f"{name:22s} <- {c['path']}  ({c['kind']}, {c['size'] / 1e6:.1f} MB)  csv={csv_path}")
    for name in REQUIRED:
        if name not in sources:
            raise PreflightError(f"missing {name}")
    return root, sources, report


def read_and_check_labels(path) -> pl.DataFrame:
    hdr = read_header(Path(path))
    if not LABEL_COLS <= set(hdr):
        raise PreflightError(f"{path}: header {hdr} lacks msno/is_churn (stale or wrong-source file)")
    df = pl.read_csv(path, schema_overrides={"msno": pl.Utf8}, infer_schema_length=10000).select("msno", "is_churn")
    if df["msno"].null_count() or df["is_churn"].null_count():
        raise PreflightError(f"{path}: null msno or is_churn")
    vals = set(df["is_churn"].unique().to_list())
    if not vals <= {0, 1}:
        raise PreflightError(f"{path}: is_churn not binary: {sorted(vals)[:10]}")
    if df["msno"].n_unique() != df.height:
        raise PreflightError(f"{path}: {df.height - df['msno'].n_unique()} duplicated msno")
    return df.with_columns(pl.col("is_churn").cast(pl.Int8))
