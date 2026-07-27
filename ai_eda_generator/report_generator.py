"""
report_generator.py — Generates EDA_Report.html and EDA_Report.pdf
from pre-computed analysis results and base64 graph images.
"""

from __future__ import annotations

import os
import base64
import datetime
from typing import Optional
import pandas as pd


# ─── HTML ─────────────────────────────────────────────────────────────────────

HTML_CSS = """
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #F4F6F8; color: #263238; }
  .header { background: linear-gradient(135deg, #0D47A1, #1976D2); color: white;
             padding: 40px 60px; }
  .header h1 { margin: 0; font-size: 2.2rem; }
  .header p  { margin: 6px 0 0; opacity: 0.85; }
  .container { max-width: 1100px; margin: 30px auto; padding: 0 30px; }
  .section { background: white; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
              padding: 30px 35px; margin-bottom: 28px; }
  .section h2 { border-left: 5px solid #1976D2; padding-left: 14px;
                margin-top: 0; color: #0D47A1; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
               gap: 16px; margin: 20px 0; }
  .kpi-card { background: #E3F2FD; border-radius: 8px; padding: 18px; text-align: center; }
  .kpi-card .val { font-size: 2rem; font-weight: 700; color: #0D47A1; }
  .kpi-card .lbl { font-size: 0.82rem; color: #546E7A; margin-top: 4px; }
  table { border-collapse: collapse; width: 100%; font-size: 0.88rem; }
  th { background: #1976D2; color: white; padding: 10px 14px; text-align: left; }
  td { padding: 8px 14px; border-bottom: 1px solid #E0E0E0; }
  tr:nth-child(even) { background: #F5F5F5; }
  .insight { background: #FFF8E1; border-left: 4px solid #FFA000;
              padding: 10px 16px; margin: 8px 0; border-radius: 4px; font-size: 0.9rem; }
  .graph { text-align: center; margin: 20px 0; }
  .graph img { max-width: 100%; border-radius: 6px; box-shadow: 0 2px 6px rgba(0,0,0,0.12); }
  footer { text-align: center; padding: 30px; color: #90A4AE; font-size: 0.8rem; }
</style>
"""


def _img_tag(b64: str) -> str:
    if not b64:
        return ""
    return f'<div class="graph"><img src="data:image/png;base64,{b64}"/></div>'


def _table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or df.empty:
        return "<p><em>No data.</em></p>"
    sub = df.head(max_rows)
    html = "<table><tr>" + "".join(f"<th>{c}</th>" for c in sub.columns) + "</tr>"
    for _, row in sub.iterrows():
        html += "<tr>" + "".join(f"<td>{v}</td>" for v in row.values) + "</tr>"
    html += "</table>"
    return html


def generate_html_report(
    filename: str,
    summary: dict,
    miss_df: pd.DataFrame,
    dup_result: dict,
    num_stats: pd.DataFrame,
    corr_result: dict,
    outlier_result: dict,
    stat_results: dict,
    vif_df: pd.DataFrame,
    fe_suggestions: list[str],
    biz_insights: list[str],
    graphs: dict,          # name → base64 PNG string
    output_path: str,
):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    n_rows = summary["n_rows"]
    n_cols = summary["n_cols"]
    miss_pct = summary["missing_pct"]
    dup_pct  = summary["duplicate_pct"]
    target   = summary["target_column"] or "Not detected"

    sections_html = ""

    # ── Overview KPIs ─────────────────────────────────────────────────────────
    sections_html += f"""
    <div class="section">
      <h2>Dataset Overview</h2>
      <div class="kpi-grid">
        <div class="kpi-card"><div class="val">{n_rows:,}</div><div class="lbl">Rows</div></div>
        <div class="kpi-card"><div class="val">{n_cols}</div><div class="lbl">Columns</div></div>
        <div class="kpi-card"><div class="val">{summary['memory_mb']} MB</div><div class="lbl">Memory</div></div>
        <div class="kpi-card"><div class="val">{miss_pct}%</div><div class="lbl">Missing</div></div>
        <div class="kpi-card"><div class="val">{dup_pct}%</div><div class="lbl">Duplicates</div></div>
        <div class="kpi-card"><div class="val">{len(summary['numeric_cols'])}</div><div class="lbl">Numeric cols</div></div>
        <div class="kpi-card"><div class="val">{len(summary['categorical_cols'])}</div><div class="lbl">Categorical cols</div></div>
        <div class="kpi-card"><div class="val">{target}</div><div class="lbl">Suspected target</div></div>
      </div>
    </div>
    """

    # ── Missing values ────────────────────────────────────────────────────────
    sections_html += f"""
    <div class="section">
      <h2>Missing Value Analysis</h2>
      {_table(miss_df.reset_index().rename(columns={"index": "column"})) if not miss_df.empty else "<p>✅ No missing values.</p>"}
      {_img_tag(graphs.get("missing_bar", ""))}
      {_img_tag(graphs.get("missing_heatmap", ""))}
    </div>
    """

    # ── Numeric stats ─────────────────────────────────────────────────────────
    if not num_stats.empty:
        sections_html += f"""
        <div class="section">
          <h2>Numeric Statistics</h2>
          {_table(num_stats.reset_index().rename(columns={"index": "column"}))}
        </div>
        """

    # ── Correlation ───────────────────────────────────────────────────────────
    sections_html += f"""
    <div class="section">
      <h2>Correlation Analysis</h2>
      {_img_tag(graphs.get("correlation_heatmap", ""))}
      {"<h3>Highly Correlated Pairs</h3>" + _table(
          pd.DataFrame(corr_result.get("high_pairs", []), columns=["Feature A", "Feature B", "Pearson r"])
      ) if corr_result.get("high_pairs") else ""}
    </div>
    """

    # ── Outlier detection ─────────────────────────────────────────────────────
    sections_html += f"""
    <div class="section">
      <h2>Outlier Detection</h2>
      {_img_tag(graphs.get("outlier_boxplot", ""))}
      {_img_tag(graphs.get("violin_plot", ""))}
    </div>
    """

    # ── Pairplot ──────────────────────────────────────────────────────────────
    if graphs.get("pairplot"):
        sections_html += f"""
        <div class="section">
          <h2>Pairplot</h2>
          {_img_tag(graphs["pairplot"])}
        </div>
        """

    # ── Target distribution ───────────────────────────────────────────────────
    if graphs.get("target_distribution"):
        sections_html += f"""
        <div class="section">
          <h2>Target Distribution</h2>
          {_img_tag(graphs["target_distribution"])}
        </div>
        """

    # ── VIF ───────────────────────────────────────────────────────────────────
    if not vif_df.empty:
        sections_html += f"""
        <div class="section">
          <h2>Multicollinearity — VIF</h2>
          {_table(vif_df)}
        </div>
        """

    # ── Feature engineering ───────────────────────────────────────────────────
    fe_html = "".join(f'<div class="insight">{s}</div>' for s in fe_suggestions)
    sections_html += f"""
    <div class="section">
      <h2>Feature Engineering Suggestions</h2>
      {fe_html or "<p>No suggestions.</p>"}
    </div>
    """

    # ── Business insights ─────────────────────────────────────────────────────
    biz_html = "".join(f'<div class="insight">{ins}</div>' for ins in biz_insights)
    sections_html += f"""
    <div class="section">
      <h2>Business Insights & Data Quality Flags</h2>
      {biz_html or "<p>No critical issues found.</p>"}
    </div>
    """

    # ── Distribution graphs ───────────────────────────────────────────────────
    dist_imgs = {k: v for k, v in graphs.items() if k.startswith("dist_")}
    if dist_imgs:
        inner = "".join(_img_tag(v) for v in list(dist_imgs.values())[:10])
        sections_html += f"""
        <div class="section">
          <h2>Distribution Plots</h2>
          {inner}
        </div>
        """

    # ── Categorical graphs ────────────────────────────────────────────────────
    cat_imgs = {k: v for k, v in graphs.items() if k.startswith("cat_")}
    if cat_imgs:
        inner = "".join(_img_tag(v) for v in list(cat_imgs.values())[:8])
        sections_html += f"""
        <div class="section">
          <h2>Categorical Plots</h2>
          {inner}
        </div>
        """

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>EDA Report — {filename}</title>
  {HTML_CSS}
</head>
<body>
  <div class="header">
    <h1>📊 EDA Report</h1>
    <p>{filename} &nbsp;·&nbsp; Generated {now} &nbsp;·&nbsp; AI Universal EDA Generator</p>
  </div>
  <div class="container">
    {sections_html}
  </div>
  <footer>Generated by AI Universal EDA Generator · {now}</footer>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_html)
    return full_html


# ─── PDF ──────────────────────────────────────────────────────────────────────

def generate_pdf_report(
    filename: str,
    summary: dict,
    biz_insights: list[str],
    fe_suggestions: list[str],
    graphs: dict,
    output_path: str,
):
    """Generate a professional PDF summary using ReportLab."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, Image as RLImage,
                                        HRFlowable, PageBreak)
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        import io as _io
    except ImportError:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    BLUE = colors.HexColor("#0D47A1")
    LIGHT = colors.HexColor("#E3F2FD")

    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=22,
                         textColor=BLUE, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=14,
                         textColor=BLUE, spaceBefore=14, spaceAfter=4)
    body = styles["BodyText"]
    small = ParagraphStyle("small", parent=body, fontSize=8)

    story = []
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Cover
    story.append(Paragraph("📊 EDA Report", h1))
    story.append(Paragraph(f"<b>Dataset:</b> {filename}", body))
    story.append(Paragraph(f"<b>Generated:</b> {now}", body))
    story.append(HRFlowable(width="100%", thickness=2, color=BLUE, spaceAfter=12))

    # KPI table
    story.append(Paragraph("Dataset Overview", h2))
    kpi_data = [
        ["Metric", "Value"],
        ["Rows", f"{summary['n_rows']:,}"],
        ["Columns", str(summary['n_cols'])],
        ["Memory", f"{summary['memory_mb']} MB"],
        ["Missing %", f"{summary['missing_pct']}%"],
        ["Duplicate %", f"{summary['duplicate_pct']}%"],
        ["Numeric cols", str(len(summary['numeric_cols']))],
        ["Categorical cols", str(len(summary['categorical_cols']))],
        ["Suspected target", summary['target_column'] or "Not detected"],
    ]
    t = Table(kpi_data, colWidths=[8*cm, 8*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("FONTSIZE",   (0, 0), (-1, -1), 10),
        ("GRID",       (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1), LIGHT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
    ]))
    story.append(t)
    story.append(Spacer(1, 14))

    # Embed correlation heatmap if available
    for graph_name in ["correlation_heatmap", "missing_bar", "outlier_boxplot"]:
        b64 = graphs.get(graph_name, "")
        if b64:
            story.append(Paragraph(graph_name.replace("_", " ").title(), h2))
            img_bytes = base64.b64decode(b64)
            img_buf = _io.BytesIO(img_bytes)
            try:
                ri = RLImage(img_buf, width=16*cm, height=8*cm)
                story.append(ri)
            except Exception:
                pass
            story.append(Spacer(1, 8))

    # Business insights
    story.append(PageBreak())
    story.append(Paragraph("Business Insights & Flags", h2))
    for ins in biz_insights:
        clean = ins.replace("**", "").replace("⚠️", "!").replace("✅", "OK").replace("🔗", "")
        story.append(Paragraph(f"• {clean}", body))
    story.append(Spacer(1, 10))

    # Feature engineering
    story.append(Paragraph("Feature Engineering Suggestions", h2))
    for sug in fe_suggestions:
        clean = sug.replace("**", "")
        story.append(Paragraph(f"• {clean}", body))

    doc.build(story)
