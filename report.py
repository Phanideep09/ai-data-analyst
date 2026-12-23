"""
report.py — One-click, self-contained HTML analysis report.

Combines what the app already knows into a single shareable file:
  1. dataset overview            2. data-cleaning report (what changed and by how much)
  3. ranked insights, each with its recommendation, and a chart where one fits
  4. a short "how to read this" note on the statistics used

The file is fully offline: styles are inline and Plotly's JS is embedded once,
so it opens anywhere without a network. All dynamic text is HTML-escaped.
"""

import html
from datetime import datetime

import pandas as pd

from insights import SEVERITIES, summarize
from visualization import insight_chart

_COLORS = {"CRITICAL": "#b91c1c", "HIGH": "#ea580c", "MEDIUM": "#ca8a04", "LOW": "#15803d", "INFO": "#2563eb"}
_OP_COLORS = {"HIGH": "#b91c1c", "MED": "#ca8a04", "LOW": "#2563eb", "INFO": "#6b7280"}

_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#111827;line-height:1.5}
h1{margin-bottom:.2rem}h2{margin-top:2.2rem;border-bottom:2px solid #e5e7eb;padding-bottom:.3rem}
.sub{color:#6b7280}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.8rem;margin:1rem 0}
.card{border:1px solid #e5e7eb;border-radius:10px;padding:.8rem 1rem}.num{font-size:1.6rem;font-weight:700}
.insight{border:1px solid #e5e7eb;border-left:6px solid var(--c);border-radius:8px;padding:.8rem 1rem;margin:1rem 0;page-break-inside:avoid}
.badge{display:inline-block;background:var(--c);color:#fff;border-radius:999px;padding:.05rem .6rem;font-size:.75rem;font-weight:600}
.rec{background:#f3f4f6;border-radius:6px;padding:.4rem .7rem;margin-top:.5rem;font-size:.92rem}
table{border-collapse:collapse;width:100%;font-size:.9rem}td,th{border-bottom:1px solid #e5e7eb;padding:.35rem .5rem;text-align:left}
.note{font-size:.85rem;color:#4b5563}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _table(df: pd.DataFrame, max_rows: int = 8) -> str:
    head = "".join(f"<th>{_e(c)}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{_e(round(v, 3) if isinstance(v, float) else v)}</td>" for v in r) + "</tr>"
                   for r in df.head(max_rows).itertuples(index=False))
    return f"<table><tr>{head}</tr>{rows}</table>"


def build_html_report(cleaned_df: pd.DataFrame, insights: list, cleaning_report=None,
                      raw_df: "pd.DataFrame | None" = None, title: str = "Data analysis report",
                      max_charts: int = 6) -> str:
    counts = summarize(insights)
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{_e(title)}</title>"
             f"<style>{_CSS}</style></head><body>",
             f"<h1>{_e(title)}</h1><div class='sub'>Generated {datetime.now():%Y-%m-%d %H:%M} · "
             f"{len(cleaned_df):,} rows × {cleaned_df.shape[1]} columns (after cleaning)</div>"]

    # ---- 1. headline numbers
    parts.append("<h2>At a glance</h2><div class='grid'>")
    for sev in SEVERITIES:
        parts.append(f"<div class='card' style='border-top:4px solid {_COLORS[sev]}'>"
                     f"<div class='num'>{counts[sev]}</div>{sev.title()}</div>")
    parts.append("</div>")

    # ---- 2. cleaning report
    if cleaning_report is not None:
        r = cleaning_report.to_dict()
        parts.append("<h2>What cleaning changed</h2><div class='grid'>")
        for label, value in (("Quality score", f"{r['quality_before']:.1f} → {r['quality_after']:.1f}"),
                             ("Rows", f"{r['rows_before']:,} → {r['rows_after']:,}"),
                             ("Missing cells", f"{r['missing_before']:,} → {r['missing_after']:,}"),
                             ("Duplicates removed", f"{r['duplicates_removed']:,}")):
            parts.append(f"<div class='card'><div class='num' style='font-size:1.2rem'>{_e(value)}</div>{label}</div>")
        parts.append("</div><table><tr><th>Severity</th><th>Operation</th></tr>")
        for op in r["operations"]:
            c = _OP_COLORS.get(op["severity"], "#6b7280")
            parts.append(f"<tr><td style='color:{c};font-weight:600'>{_e(op['severity'])}</td>"
                         f"<td>{_e(op['description'])}</td></tr>")
        parts.append("</table>")

    # ---- 3. insights
    parts.append("<h2>Findings</h2>")
    shown = [i for i in insights if i.severity != "INFO"] or insights
    charts_used, first_chart = 0, True
    for ins in shown:
        parts.append(f"<div class='insight' style='--c:{_COLORS[ins.severity]}'>"
                     f"<span class='badge'>{_e(ins.severity)}</span> <b>{_e(ins.title)}</b> "
                     f"<span class='sub'>· {_e(ins.category)}</span><p>{_e(ins.message)}</p>")
        if ins.recommendation:
            parts.append(f"<div class='rec'>💡 {_e(ins.recommendation)}</div>")
        if charts_used < max_charts:
            fig = insight_chart(ins)
            if fig is not None:
                fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
                parts.append(fig.to_html(full_html=False, include_plotlyjs=True if first_chart else False))
                first_chart = False
                charts_used += 1
        parts.append("</div>")
    info = [i for i in insights if i.severity == "INFO"]
    if info and shown is not insights:
        parts.append("<h2>Also noted</h2><ul>" + "".join(
            f"<li><b>{_e(i.title)}</b> — {_e(i.message)}</li>" for i in info) + "</ul>")

    # ---- 4. method note
    parts.append("<h2>How to read this</h2><p class='note'>Correlations are tested with a Fisher-z test; "
                 "group differences with a permutation test (effect size η²). Both are Bonferroni-corrected "
                 "for the number of comparisons, so a reported pattern is unlikely to be noise — but the "
                 "findings describe association, not cause. Where nothing survives the correction, the report "
                 "says so instead of inventing a story.</p></body></html>")
    return "".join(parts)
