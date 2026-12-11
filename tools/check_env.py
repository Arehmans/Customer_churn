"""Print environment info (Python, packages, CPU/RAM, 7-Zip, Kaggle token) to the console and runs/environment.json."""
import importlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "cpu_count": os.cpu_count()}
for m in ["numpy", "pandas", "polars", "pyarrow", "sklearn", "lightgbm", "matplotlib", "yaml", "py7zr", "kaggle", "pytest"]:
    try:
        mod = importlib.import_module(m)
        info[m] = getattr(mod, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        info[m] = f"MISSING ({type(e).__name__})"
try:
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                    ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
    s = MS(); s.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    info["ram_total_gb"] = round(s.ullTotalPhys / 2**30, 1)
    info["ram_available_gb"] = round(s.ullAvailPhys / 2**30, 1)
except Exception:  # noqa: BLE001
    pass
info["sevenzip_cli"] = shutil.which("7z") or (r"C:\Program Files\7-Zip\7z.exe" if Path(r"C:\Program Files\7-Zip\7z.exe").exists() else None)
info["disk_free_gb"] = round(shutil.disk_usage(ROOT).free / 2**30, 1)
from setup_data import token_sources  # noqa: E402
info["kaggle_token_sources"] = token_sources()
for k, v in info.items():
    print(f"{k:22s} {v}")
(ROOT / "runs").mkdir(exist_ok=True)
(ROOT / "runs" / "environment.json").write_text(json.dumps(info, indent=2, default=str))
