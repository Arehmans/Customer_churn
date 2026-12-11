"""LaTeX rows for the freshness table from freshness_subgroups.csv. Usage: python make_freshness_table.py <csv> <out.tex>"""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
NAME = {"xgboost": "XGBoost", "catboost": "CatBoost", "lightgbm": "LightGBM", "ft_transformer": "FT-Transformer", "logreg": "Logistic regression"}
SG = ["all", "returning", "unseen", "established", "new_by_tenure"]
m = lambda x: (f"{x:.3f}" if round(x, 3) != 0 else "0.000").replace("-", "$-$")
rows = []
for k, nm in NAME.items():
    cells = [nm]
    for s in SG:
        r = d[(d.model == k) & (d.subgroup == s)].iloc[0]
        # report change as stale - fresh (negative = loss)
        cells.append(r"\makecell{" + f"{m(-r.delta)}" + r"\\ {\scriptsize [" + f"{m(-r.ci_hi)}, {m(-r.ci_lo)}" + r"]}}")
    rows.append(" & ".join(cells) + r" \\")
n = d[d.model == "xgboost"].set_index("subgroup")
rows.append(r"\midrule")
rows.append("IDs & " + " & ".join(f"{int(n.loc[s,'n']):,}" for s in SG) + r" \\")
rows.append("Churn rate & " + " & ".join(f"{100*n.loc[s,'prev']:.1f}\\%" for s in SG) + r" \\")
rows.append("XGBoost AP, fresh & " + " & ".join(f"{n.loc[s,'ap_fresh']:.3f}" for s in SG) + r" \\")
rows.append("XGBoost AP, stale & " + " & ".join(f"{n.loc[s,'ap_stale']:.3f}" for s in SG) + r" \\")
open(sys.argv[2], "w").write("\n".join(rows) + "\n")
