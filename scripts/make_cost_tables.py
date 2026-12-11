"""Build the CAC-vs-Chow cost tables (main: XGBoost; supplement: all 36 settings) from E8a_strong_baselines.csv.
Usage: python make_cost_tables.py <study_full_dir> <out_dir>"""
import sys, pandas as pd
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
e = pd.read_csv(src / "E8a_strong_baselines.csv")
key = ["model", "c_abs", "c_fn"]
chow = e[e.rule.str.startswith("Chow")].set_index(key)
two = e[e.rule.str.startswith("cost-tuned")].set_index(key)
cac = e[e.rule == "SAGA"].set_index(key)
t = pd.DataFrame({"cac": cac.march_cost, "chow": chow.march_cost, "two": two.march_cost,
                  "d": chow.saga_minus_rule, "lo": chow.ci95_low, "hi": chow.ci95_high,
                  "ref_cac": 1 - cac.decided, "ref_chow": 1 - chow.decided}).reset_index()
t["rev"] = t.c_abs
NAME = {"xgboost": "XGBoost", "catboost": "CatBoost", "lightgbm": "LightGBM"}

def f(x, k=4):
    return f"{x:.{k}f}".replace("-", "$-$")

def rows(df, with_model):
    lines = []
    for _, r in df.iterrows():
        best = min(r.cac, r.chow, r.two, r.rev)
        def b(x):
            s = f(x)
            return r"\textbf{" + s + "}" if abs(x - best) < 1e-12 else s
        sig = "" if (r.lo > 0 or r.hi < 0) else r"$^{\dagger}$"
        cells = ([NAME[r.model]] if with_model else []) + [f"{r.c_abs:g}", f"{r.c_fn:g}", b(r.cac), b(r.chow), b(r.two), b(r.rev),
                 f"{f(r.d)} [{f(r.lo)}, {f(r.hi)}]{sig}", f"{100*r.ref_cac:.1f}", f"{100*r.ref_chow:.1f}"]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)

head = r"$\cab$ & $\cfn$ & CAC & Chow & Two-thr. & Review all & CAC $-$ Chow [95\% CI] & CAC & Chow \\"
x = t[t.model == "xgboost"].sort_values(["c_abs", "c_fn"])
(out / "tab_cost_xgb.tex").write_text(rows(x, False) + "\n")
a = t.sort_values(["model", "c_abs", "c_fn"])
(out / "tab_cost_all.tex").write_text(rows(a, True) + "\n")
n_rev = int(((t.rev < t[["cac", "chow", "two"]].min(axis=1))).sum())
print("settings where review-all is cheapest:", n_rev)
print("CAC-Chow: lower", int((t.d < 0).sum()), "higher", int((t.d > 0).sum()), "CI covers 0", int(((t.lo <= 0) & (t.hi >= 0)).sum()))
print("CAC-Chow mean", t.d.mean(), "median", t.d.median(), "min", t.d.min(), "max", t.d.max())
print(t[t.c_abs < 1].groupby("model")[["ref_cac", "ref_chow"]].agg(["min", "max"]).round(3))
print(t[t.c_abs == 1][["ref_cac", "ref_chow"]].max())
