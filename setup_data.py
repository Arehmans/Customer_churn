"""Download / check the WSDM - KKBox's Churn Prediction Challenge data (Kaggle competition
`kkbox-churn-prediction-challenge`; NOT the KKBox Music Recommendation Challenge).

  python setup_data.py --check        what is in data/raw, and whether the Kaggle token is found
  python setup_data.py --download     download the needed files with the Kaggle API (your local token)

Needs a Kaggle API token (one of: %USERPROFILE%\\.kaggle\\access_token, %USERPROFILE%\\.kaggle\\kaggle.json,
KAGGLE_API_TOKEN, or `kaggle auth login`) and the competition rules accepted on kaggle.com.
Only the files the benchmark needs are downloaded (labels + transactions, ~0.5 GB compressed);
user_logs (~7 GB) is skipped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from kkchurn.config import COMPETITION  # noqa: E402

RAW = ROOT / "data" / "raw"
DATASET_DIR = RAW / COMPETITION
NEEDED = ["train.csv.7z", "train_v2.csv.7z", "transactions.csv.7z", "transactions_v2.csv.7z"]
OPTIONAL_EXTRA = ["members_v3.csv.7z"]          # not used by the benchmark; --with-members
MUSIC_REC_FILES = {"songs.csv.7z", "song_extra_info.csv.7z", "songs.csv", "song_extra_info.csv"}


def token_sources() -> list:
    home = Path.home() / ".kaggle"
    found = []
    if os.environ.get("KAGGLE_API_TOKEN"):
        found.append("KAGGLE_API_TOKEN env var")
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        found.append("KAGGLE_USERNAME/KAGGLE_KEY env vars")
    for f in ("access_token", "kaggle.json"):
        if (home / f).is_file():
            found.append(str(home / f))
    if (home / "credentials.json").is_file():
        found.append(str(home / "credentials.json") + " (OAuth login)")
    return found


def get_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"kaggle package not importable ({e}). Run: .venv\\Scripts\\pip install kaggle six")
    api = KaggleApi()
    try:
        api.authenticate()
    except (Exception, SystemExit) as e:
        raise SystemExit("Kaggle authentication failed. Create a token at https://www.kaggle.com/settings/api and save "
                         "it as %USERPROFILE%\\.kaggle\\access_token (or kaggle.json), then run again.\n"
                         f"Details: {e}")
    return api


def _attr(o, *names):
    for n in names:
        v = getattr(o, n, None)
        if v is not None:
            return v
        if isinstance(o, dict) and n in o:
            return o[n]
    return None


def list_files(api, competition=COMPETITION) -> list:
    out, token = [], None
    while True:
        r = api.competition_list_files(competition, page_token=token, page_size=200)
        for f in (_attr(r, "files") or []):
            out.append(dict(name=str(_attr(f, "name", "ref")), size=_attr(f, "total_bytes", "totalBytes", "size")))
        token = _attr(r, "next_page_token", "nextPageToken")
        if not token:
            return out


def plan_downloads(listing: list, wanted: list) -> dict:
    """Map each wanted basename to exactly one listed competition file. Refuses Music Recommendation listings."""
    names = [f["name"] for f in listing]
    if any(Path(n).name in MUSIC_REC_FILES for n in names):
        raise SystemExit("The listed files look like the KKBox *Music Recommendation* challenge; refusing.")
    plan = {}
    for w in wanted:
        hits = [f for f in listing if Path(f["name"]).name == w]
        if len(hits) == 0:
            raise SystemExit(f"{w} not found in the competition file list: {names}")
        if len(hits) > 1:
            raise SystemExit(f"{w} listed more than once: {[h['name'] for h in hits]}")
        plan[w] = hits[0]
    return plan


def sha256(path: Path, chunk=8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _unwrap_zip(path: Path, want: str) -> Path:
    """Kaggle may wrap a file in a .zip; extract the member named `want` next to it."""
    with zipfile.ZipFile(path) as z:
        members = [m for m in z.namelist() if Path(m).name == want]
        if len(members) != 1:
            raise SystemExit(f"{path}: expected one member {want}, found {z.namelist()}")
        target = path.parent / want
        with z.open(members[0]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    path.unlink()
    return target


def download(with_members=False, force=False):
    api = get_api()
    listing = list_files(api)
    print(f"{COMPETITION}: {len(listing)} files listed")
    for f in listing:
        print(f"   {f['name']:55s} {f['size'] or 0:>15,}")
    wanted = NEEDED + (OPTIONAL_EXTRA if with_members else [])
    plan = plan_downloads(listing, wanted)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATASET_DIR / "DOWNLOAD_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for w, f in plan.items():
        dest_dir = DATASET_DIR / Path(f["name"]).parent
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / w
        if dest.exists() and not force and manifest.get(f["name"], {}).get("sha256"):
            m = manifest[f["name"]]
            if dest.stat().st_size == m["size_bytes"]:
                print(f"already downloaded: {dest} ({m['size_bytes']:,} bytes)")
                continue
        print(f"downloading {f['name']} -> {dest_dir}")
        # the Kaggle client keeps the file's nested directory under `path` itself
        api.competition_download_file(COMPETITION, f["name"], path=str(DATASET_DIR), force=force, quiet=False)
        if not dest.exists():
            zipped = dest_dir / (w + ".zip")
            if zipped.exists():
                _unwrap_zip(zipped, w)
        if not dest.exists():
            raise SystemExit(f"download of {f['name']} did not produce {dest}; files there: {os.listdir(dest_dir)}")
        manifest[f["name"]] = dict(local_path=str(dest), size_bytes=dest.stat().st_size, listed_size=f["size"],
                                   sha256=sha256(dest), downloaded_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                                   competition=COMPETITION)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"   ok: {dest.stat().st_size:,} bytes")
    print(f"manifest: {manifest_path}")


def check() -> bool:
    print(f"Kaggle token sources found: {token_sources() or 'NONE'}")
    print(f"data folder: {RAW}")
    ok = True
    for w in NEEDED:
        hits = list(RAW.rglob(w)) + list(RAW.rglob(w[:-3]))
        print(f"   {w:28s} {'FOUND ' + ', '.join(str(h) for h in hits) if hits else 'missing'}")
        ok &= bool(hits) or w == "transactions_v2.csv.7z"
    print("ready" if ok else "not ready: run setup_data.py --download")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--with-members", action="store_true", help="also download members_v3.csv.7z (unused)")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    a = ap.parse_args(argv)
    if a.download:
        download(a.with_members, a.force)
        return 0 if check() else 1
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
