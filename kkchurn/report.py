"""A static index.html per run (opened by the .cmd launchers), plus a short Markdown summary."""
from __future__ import annotations

import html
import json

import pandas as pd

from .pipeline import ABS_COLS, DEC_COLS, NOTES, PROB_COLS, table


def _tbl(df: pd.DataFrame) -> str:
    return df.to_html(float_format=lambda v: f"{v:.4f}", border=0, classes="t", na_rep="")


def write_report(ctx):
    P, cfg = ctx.paths, ctx.cfg
    res = ctx.res
    scope = {"fixture": "SYNTHETIC FIXTURE - numbers only test the code path and are NOT results.",
             "kaggle": ("SMOKE RUN on a hash-sampled subset of customers - not the full benchmark."
                        if cfg["run_mode"] == "smoke" else "FULL-DATA RUN on all official February and March IDs.")}
    banner = scope[cfg["data_source"]]
    parts = [f"<h1>KKBox churn benchmark - run <code>{html.escape(cfg['run_name'])}</code></h1>",
             f"<p class='banner'>{html.escape(banner)}</p>",
             "<h2>Interpretation notes</h2><ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in NOTES) + "</ul>",
             "<h2>Sources</h2>" + _tbl(pd.DataFrame([{k: v for k, v in s.items() if k != "header"}
                                                    for s in ctx.sources.values()])),
             "<h2>transactions_v2 decision</h2><pre>" + html.escape(json.dumps(ctx.v2, indent=2, default=str)) + "</pre>",
             "<h2>Cohort overlap (February vs March)</h2>" + _tbl(pd.DataFrame([ctx.overlap])),
             "<h2>February splits</h2>" + _tbl(pd.DataFrame(ctx.split_sizes).T),
             "<h2>March probability metrics</h2>" + _tbl(table(res, "march_out_of_time", "probability", cols=PROB_COLS)),
             "<h2>March decision metrics</h2>" + _tbl(table(res, "march_out_of_time", "decision", cols=DEC_COLS)),
             "<h2>March abstention (calibrated ensemble)</h2>"
             "<p>Prediction-set coverage = true label inside the conformal set. Singleton decision coverage = share "
             "decided. Selective risk = error rate among decided. Churn recall (all churners) counts abstained churners "
             "as missed.</p>" + _tbl(table(res, "march_out_of_time", "abstention", cols=ABS_COLS)),
             "<h2>March probability metrics: returning vs unseen IDs</h2>"
             + _tbl(pd.read_csv(P.out_dir / "march_probability_by_subgroup.csv", index_col=[0, 1])),
             "<h2>Ablations</h2>" + _tbl(ctx.abl),
             ]
    if len(ctx.boot):
        parts.append("<h2>Paired bootstrap (within-March sampling uncertainty only)</h2>" + _tbl(ctx.boot))
    for f in ["pr_curves_march.png", "calibration_march.png", "risk_coverage_march.png"]:
        parts.append(f"<h2>{f}</h2><img src='{f}' style='max-width:100%'>")
    parts.append("<h2>Self-tests</h2>" + _tbl(pd.read_csv(P.out_dir / "self_tests.csv")))
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#191919}"
           ".banner{background:#fff4d6;padding:8px 12px;border-left:4px solid #f2a600}"
           "table.t{border-collapse:collapse;font-size:12px;margin:8px 0}table.t td,table.t th{padding:3px 8px;"
           "border-bottom:1px solid #e7e7e7;text-align:right}pre{background:#f6f6f6;padding:8px;font-size:12px}")
    (P.out_dir / "index.html").write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>KKBox churn {html.escape(cfg['run_name'])}</title>"
        f"<style>{css}</style></head><body>{''.join(parts)}</body></html>", encoding="utf-8")
