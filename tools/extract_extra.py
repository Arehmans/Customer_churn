"""Extract members_v3.csv and user_logs.csv (+ user_logs_v2.csv) into work/extract with manifests (reused on rerun)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kkchurn.preflight import extract_7z  # noqa: E402

DS = ROOT / "data" / "raw" / "kkbox-churn-prediction-challenge"
names = sys.argv[1:] or ["members_v3.csv", "user_logs.csv", "user_logs_v2.csv"]
for n in names:
    hits = list(DS.rglob(n + ".7z"))
    if len(hits) != 1:
        print(f"{n}: expected one archive, found {hits}")
        continue
    p = hits[0]
    st = p.stat()
    t = extract_7z(dict(name=n, path=p, kind="7z", size=st.st_size, mtime=st.st_mtime), ROOT / "work" / "extract")
    print(f"{n} -> {t} ({t.stat().st_size:,} bytes)", flush=True)
