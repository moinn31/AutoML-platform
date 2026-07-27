"""
model_report.py — Phase 11: AI Model Report Generation
Generates a professional Model_Report.pdf + Model_Report.html
covering the complete ML pipeline: dataset → cleaning → features → training → best model.
"""

from __future__ import annotations

import os
import io
import base64
import datetime
import json
from typing import Optional
import pandas as pd
import numpy as np


# ─── HTML report ─────────────────────────────────────────────────────────────

MODEL_CSS = """
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', Arial, sans-serif; background: #F4F6F8; color: #263238; }
  .cover { background: linear-gradient(135deg, #0D47A1 0%, #1565C0 50%, #0288D1 100%);
           color: white; padding: 60px; min-height: 220px; }
  .cover h1 { font-size: 2.6rem; font-weight: 700; letter-spacing: -0.5px; }
  .cover .sub { font-size: 1.1rem; opacity: 0.85; margin-top: 10px; }
  .cover .meta { font-size: 0.85rem; opacity: 0.7; margin-top: 20px; }
  .toc { background: white; padding: 30px 60px; border-bottom: 2px solid #E3F2FD; }
  .toc h2 { color: #0D47A1; font-size: 1.1rem; margin-bottom: 14px; }
  .toc ol { padding-left: 20px; line-height: 2; color: #546E7A; font-size: 0.9rem; }
  .container { max-width: 1080px; margin: 30px auto; padding: 0 30px 60px; }
  .section { background: white; border-radius: 12px;
              box-shadow: 0 2px 12px rgba(0,0,0,0.07); padding: 35px 40px; margin-bottom: 28px; }
  .section h2 { font-size: 1.3rem; color: #0D47A1;
                border-left: 5px solid #1976D2; padding-left: 14px; margin-bottom: 18px; }
  .section h3 { font-size: 1rem; color: #37474F; margin: 18px 0 10px; }
  .kpi-row { display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }
  .kpi { flex: 1; min-width: 120px; background: #E3F2FD; border-radius: 10px;
          padding: 16px; text-align: center; }
  .kpi .val { font-size: 1.8rem; font-weight: 700; color: #0D47A1; }
  .kpi .lbl { font-size: 0.75rem; color: #546E7A; margin-top: 4px; }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 20px;
            font-size: 0.78rem; font-weight: 600; }
  .badge-green  { background: #E8F5E9; color: #2E7D32; }
  .badge-blue   { background: #E3F2FD; color: #1565C0; }
  .badge-orange { background: #FFF3E0; color: #E65100; }
  .badge-red    { background: #FFEBEE; color: #C62828; }
  table { border-collapse: collapse; width: 100%; font-size: 0.87rem; margin: 12px 0; }
  th { background: #1976D2; color: white; padding: 10px 14px; text-align: left; }
  td { padding: 8px 14px; border-bottom: 1px solid #ECEFF1; }
  tr:nth-child(even) td { background: #F5F5F5; }
  tr.best td { background: #E8F5E9 !important; font-weight: 600; }
  .graph-row { display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }
  .graph-cell { flex: 1; min-width: 300px; }
  .graph-cell img { width: 100%; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
  .insight { background: #FFF8E1; border-left: 4px solid #FFA000;
              padding: 10px 16px; margin: 8px 0; border-radius: 0 6px 6px 0; font-size: 0.88rem; }
  .insight.good { background: #E8F5E9; border-color: #388E3C; }
  .insight.warn { background: #FFF3E0; border-color: #F57C00; }
  .insight.bad  { background: #FFEBEE; border-color: #D32F2F; }
  .step { display: flex; align-items: flex-start; gap: 16px; margin: 10px 0; }
  .step .num { background: #1976D2; color: white; border-radius: 50%;
                width: 28px; height: 28px; display: flex; align-items: center;
                justify-content: center; font-size: 0.8rem; font-weight: 700; flex-shrink: 0; }
  .step .txt { font-size: 0.88rem; line-height: 1.6; padding-top: 4px; }
  pre { background: #ECEFF1; padding: 12px; border-radius: 6px; font-size: 0.8rem;
        overflow-x: auto; line-height: 1.6; }
  footer { text-align: center; color: #90A4AE; font-size: 0.78rem; padding: 30px; }
  .model-winner { background: linear-gradient(90deg,#E8F5E9,#F1F8E9);
                   border: 2px solid #4CAF50; border-radius: 10px; padding: 20px 28px;
                   margin: 16px 0; }
  .model-winner .name { font-size: 1.4rem; font-weight: 700; color: #2E7D32; }
  .model-winner .score { font-size: 1rem; color: #388E3C; margin-top: 4px; }
  @media print { body { background: white; } .section { box-shadow: none; } }
</style>
"""


def _img(b64: str, caption: str = "") -> str:
    if not b64:
        return ""
    cap = f"<p style='text-align:center;font-size:0.78rem;color:#78909C;margin-top:4px'>{caption}</p>" if caption else ""
    return f'<div><img src="data:image/png;base64,{b64}" style="width:100%;border-radius:8px"/>{cap}</div>'


def _table_html(df: pd.DataFrame, best_row_idx: int = -1, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "<p><em>No data.</em></p>"
    sub = df.head(max_rows)
    html = "<table><tr>" + "".join(f"<th>{c}</th>" for c in sub.columns) + "</tr>"
    for i, (_, row) in enumerate(sub.iterrows()):
        cls = ' class="best"' if i == best_row_idx else ""
        html += f"<tr{cls}>" + "".join(f"<td>{v}</td>" for v in row.values) + "</tr>"
    html += "</table>"
    return html


def generate_html_model_report(
    filename: str,
    dataset_summary: dict,
    cleaning_summary: dict,
    cleaning_audit: list[dict],
    fe_result: dict,
    problem_info: dict,
    target_col: str,
    leaderboard_df: pd.DataFrame,
    best_result: dict,
    xai_graphs: dict,
    fi_df: Optional[pd.DataFrame],
    model_metrics_path: str,
    output_path: str,
) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    problem_type = problem_info.get("type", "unknown")
    best_name = best_result.get("model_name", "—")
    is_binary = problem_info.get("is_binary", True)

    # ── Cover ─────────────────────────────────────────────────────────────────
    cover = f"""
    <div class="cover">
      <h1>🤖 AI ML Model Report</h1>
      <div class="sub">Automated Machine Learning Pipeline — End-to-End Analysis</div>
      <div class="meta">
        Dataset: <strong>{filename}</strong> &nbsp;·&nbsp;
        Problem: <strong>{problem_type.title()}</strong> &nbsp;·&nbsp;
        Target: <strong>{target_col}</strong> &nbsp;·&nbsp;
        Generated: {now}
      </div>
    </div>
    """

    # ── TOC ───────────────────────────────────────────────────────────────────
    toc = """
    <div class="toc">
      <h2>📋 Table of Contents</h2>
      <ol>
        <li>Dataset Summary</li>
        <li>Intelligent Data Cleaning</li>
        <li>Feature Engineering</li>
        <li>Problem Detection & Target Analysis</li>
        <li>Model Training & Evaluation</li>
        <li>Leaderboard</li>
        <li>Best Model & Explainability</li>
        <li>Business Recommendations</li>
        <li>Limitations & Future Improvements</li>
      </ol>
    </div>
    """

    sections = ""

    # ── 1. Dataset Summary ────────────────────────────────────────────────────
    n_rows = dataset_summary.get("n_rows", 0)
    n_cols = dataset_summary.get("n_cols", 0)
    miss_pct = dataset_summary.get("missing_pct", 0)
    dup_pct = dataset_summary.get("duplicate_pct", 0)
    mem = dataset_summary.get("memory_mb", 0)

    sections += f"""
    <div class="section">
      <h2>1 — Dataset Summary</h2>
      <div class="kpi-row">
        <div class="kpi"><div class="val">{n_rows:,}</div><div class="lbl">Total Rows</div></div>
        <div class="kpi"><div class="val">{n_cols}</div><div class="lbl">Columns</div></div>
        <div class="kpi"><div class="val">{mem:.1f} MB</div><div class="lbl">Memory</div></div>
        <div class="kpi"><div class="val">{miss_pct}%</div><div class="lbl">Missing</div></div>
        <div class="kpi"><div class="val">{dup_pct}%</div><div class="lbl">Duplicates</div></div>
        <div class="kpi"><div class="val">{len(dataset_summary.get('numeric_cols', []))}</div><div class="lbl">Numeric cols</div></div>
        <div class="kpi"><div class="val">{len(dataset_summary.get('categorical_cols', []))}</div><div class="lbl">Cat cols</div></div>
      </div>
      <h3>Column Composition</h3>
      <p>
        <span class="badge badge-blue">Numeric: {len(dataset_summary.get('numeric_cols', []))}</span> &nbsp;
        <span class="badge badge-green">Categorical: {len(dataset_summary.get('categorical_cols', []))}</span> &nbsp;
        <span class="badge badge-orange">Datetime: {len(dataset_summary.get('datetime_cols', []))}</span> &nbsp;
        <span class="badge badge-red">ID cols (excluded): {len(dataset_summary.get('id_cols', []))}</span> &nbsp;
        <span class="badge" style="background:#F3E5F5;color:#6A1B9A">Constant (dropped): {len(dataset_summary.get('constant_cols', []))}</span>
      </p>
    </div>
    """

    # ── 2. Data Cleaning ──────────────────────────────────────────────────────
    c_orig = cleaning_summary.get("original_shape", (0, 0))
    c_clean = cleaning_summary.get("cleaned_shape", (0, 0))
    c_actions = cleaning_summary.get("total_actions", 0)
    issues_by_type = cleaning_summary.get("issues_by_type", {})
    miss_before = cleaning_summary.get("missing_before", 0)
    miss_after = cleaning_summary.get("missing_after", 0)

    issue_badges = " ".join(
        f'<span class="badge badge-orange">{k}: {v}</span>'
        for k, v in issues_by_type.items()
    )
    audit_html = _table_html(
        pd.DataFrame(cleaning_audit).head(20) if cleaning_audit else pd.DataFrame()
    )

    sections += f"""
    <div class="section">
      <h2>2 — Intelligent Data Cleaning</h2>
      <div class="kpi-row">
        <div class="kpi"><div class="val">{c_orig[0]:,}×{c_orig[1]}</div><div class="lbl">Before (rows×cols)</div></div>
        <div class="kpi"><div class="val">{c_clean[0]:,}×{c_clean[1]}</div><div class="lbl">After (rows×cols)</div></div>
        <div class="kpi"><div class="val">{cleaning_summary.get('rows_removed',0):,}</div><div class="lbl">Rows removed</div></div>
        <div class="kpi"><div class="val">{cleaning_summary.get('cols_removed',0)}</div><div class="lbl">Cols removed</div></div>
        <div class="kpi"><div class="val">{c_actions}</div><div class="lbl">Total actions</div></div>
        <div class="kpi"><div class="val">{miss_before:,}→{miss_after:,}</div><div class="lbl">Missing cells</div></div>
      </div>
      <h3>Issues Detected & Fixed</h3>
      <p>{issue_badges or "None"}</p>
      <h3>Cleaning Audit Trail (top 20)</h3>
      {audit_html}
    </div>
    """

    # ── 3. Feature Engineering ────────────────────────────────────────────────
    roles = fe_result.get("roles", {})
    new_features = fe_result.get("new_features", [])
    removed_lv = fe_result.get("removed_low_var", [])
    feat_names = fe_result.get("feature_names", [])

    sections += f"""
    <div class="section">
      <h2>3 — Feature Engineering</h2>
      <div class="kpi-row">
        <div class="kpi"><div class="val">{len(feat_names)}</div><div class="lbl">Final features</div></div>
        <div class="kpi"><div class="val">{len(new_features)}</div><div class="lbl">Engineered features</div></div>
        <div class="kpi"><div class="val">{len(removed_lv)}</div><div class="lbl">Low-variance removed</div></div>
        <div class="kpi"><div class="val">{len(roles.get('numeric', []))}</div><div class="lbl">Numeric cols</div></div>
        <div class="kpi"><div class="val">{len(roles.get('categorical_low', []) + roles.get('categorical_high', []))}</div><div class="lbl">Categorical cols</div></div>
        <div class="kpi"><div class="val">{len(roles.get('datetime', []))}</div><div class="lbl">Datetime cols</div></div>
      </div>
      <h3>Transformations Applied</h3>
      <div class="step"><div class="num">1</div><div class="txt"><strong>Binary encoding</strong> — mapped Yes/No, True/False → 0/1</div></div>
      <div class="step"><div class="num">2</div><div class="txt"><strong>Log transform</strong> — applied to right-skewed positive numeric columns: {", ".join([f for f in new_features if "_log" in f][:8]) or "None"}</div></div>
      <div class="step"><div class="num">3</div><div class="txt"><strong>Datetime features</strong> — extracted Year, Month, Day, DayOfWeek, Quarter, IsWeekend</div></div>
      <div class="step"><div class="num">4</div><div class="txt"><strong>One-Hot Encoding</strong> — applied to low-cardinality categoricals (≤10 unique)</div></div>
      <div class="step"><div class="num">5</div><div class="txt"><strong>Ordinal Encoding</strong> — applied to high-cardinality categoricals (11–50 unique)</div></div>
      <div class="step"><div class="num">6</div><div class="txt"><strong>StandardScaler</strong> — all numeric features standardised to mean=0, std=1</div></div>
      <div class="step"><div class="num">7</div><div class="txt"><strong>Low-variance removal</strong> — removed {len(removed_lv)} near-zero-variance features: {", ".join(removed_lv[:6]) or "None"}</div></div>
      {"<h3>Final Feature Names</h3><pre>" + ", ".join(feat_names[:40]) + ("…" if len(feat_names) > 40 else "") + "</pre>" if feat_names else ""}
    </div>
    """

    # ── 4. Problem Detection ─────────────────────────────────────────────────
    ptype = problem_info.get("type", "unknown").title()
    rationale = problem_info.get("rationale", "")
    metric = problem_info.get("metric", "")
    n_classes = problem_info.get("n_classes")
    class_dist = problem_info.get("class_distribution", {})
    is_imbalanced = problem_info.get("is_imbalanced", False)

    class_dist_html = ""
    if class_dist:
        rows_html = "".join(
            f"<tr><td>{k}</td><td>{v*100:.1f}%</td></tr>"
            for k, v in list(class_dist.items())[:10]
        )
        class_dist_html = f"""
        <h3>Class Distribution</h3>
        <table><tr><th>Class</th><th>Frequency</th></tr>{rows_html}</table>
        """
        if is_imbalanced:
            class_dist_html += '<div class="insight warn">⚖️ <strong>Class Imbalance Detected</strong> — dominant class exceeds 80%. The primary metric has been set to F1 (weighted) to account for imbalance. Consider SMOTE or class_weight="balanced".</div>'

    sections += f"""
    <div class="section">
      <h2>4 — Problem Detection & Target Analysis</h2>
      <div class="kpi-row">
        <div class="kpi"><div class="val">{ptype}</div><div class="lbl">Problem Type</div></div>
        <div class="kpi"><div class="val">{target_col}</div><div class="lbl">Target Column</div></div>
        <div class="kpi"><div class="val">{metric.upper() if metric else "—"}</div><div class="lbl">Primary Metric</div></div>
        {"<div class='kpi'><div class='val'>" + str(n_classes) + "</div><div class='lbl'>Classes</div></div>" if n_classes else ""}
      </div>
      <p style="margin:10px 0;color:#546E7A">{rationale}</p>
      {class_dist_html}
    </div>
    """

    # ── 5. Model Training ─────────────────────────────────────────────────────
    n_models = len(leaderboard_df) if leaderboard_df is not None and not leaderboard_df.empty else 0

    sections += f"""
    <div class="section">
      <h2>5 — Model Training Overview</h2>
      <div class="kpi-row">
        <div class="kpi"><div class="val">{n_models}</div><div class="lbl">Models Trained</div></div>
        <div class="kpi"><div class="val">{ptype}</div><div class="lbl">Problem Type</div></div>
        <div class="kpi"><div class="val">5-fold CV</div><div class="lbl">Validation Strategy</div></div>
        <div class="kpi"><div class="val">80/20</div><div class="lbl">Train/Test Split</div></div>
        <div class="kpi"><div class="val">Optuna</div><div class="lbl">Tuning Method</div></div>
        <div class="kpi"><div class="val">Top-3</div><div class="lbl">Models Tuned</div></div>
      </div>
      <h3>Training Steps</h3>
      <div class="step"><div class="num">1</div><div class="txt">Dataset split into 80% train / 20% test (stratified for classification)</div></div>
      <div class="step"><div class="num">2</div><div class="txt">All {n_models} models trained on training set with default hyperparameters</div></div>
      <div class="step"><div class="num">3</div><div class="txt">5-fold cross-validation performed for each model</div></div>
      <div class="step"><div class="num">4</div><div class="txt">Top-3 models selected by primary metric for Optuna hyperparameter tuning</div></div>
      <div class="step"><div class="num">5</div><div class="txt">Best model re-evaluated on held-out test set after tuning</div></div>
    </div>
    """

    # ── 6. Leaderboard ────────────────────────────────────────────────────────
    lb_html = _table_html(leaderboard_df, best_row_idx=0) if leaderboard_df is not None else "<p>No results.</p>"

    sections += f"""
    <div class="section">
      <h2>6 — Model Leaderboard</h2>
      <p style="color:#546E7A;margin-bottom:12px">
        ✓ = Optuna-tuned &nbsp;·&nbsp; Sorted by primary metric &nbsp;·&nbsp;
        <span style="background:#E8F5E9;padding:2px 8px;border-radius:4px">Green row = best model</span>
      </p>
      {lb_html}
    </div>
    """

    # ── 7. Best Model ─────────────────────────────────────────────────────────
    best_metrics_html = ""
    if problem_type == "classification":
        best_metrics_html = f"""
        <div class="kpi-row">
          <div class="kpi"><div class="val">{best_result.get('accuracy', '—')}</div><div class="lbl">Accuracy</div></div>
          <div class="kpi"><div class="val">{best_result.get('f1', '—')}</div><div class="lbl">F1 Score</div></div>
          <div class="kpi"><div class="val">{best_result.get('auc', '—')}</div><div class="lbl">ROC-AUC</div></div>
          <div class="kpi"><div class="val">{best_result.get('precision', '—')}</div><div class="lbl">Precision</div></div>
          <div class="kpi"><div class="val">{best_result.get('recall', '—')}</div><div class="lbl">Recall</div></div>
          <div class="kpi"><div class="val">{best_result.get('cv_mean', '—')}</div><div class="lbl">CV Mean</div></div>
        </div>
        """
    else:
        best_metrics_html = f"""
        <div class="kpi-row">
          <div class="kpi"><div class="val">{best_result.get('r2', '—')}</div><div class="lbl">R²</div></div>
          <div class="kpi"><div class="val">{best_result.get('rmse', '—')}</div><div class="lbl">RMSE</div></div>
          <div class="kpi"><div class="val">{best_result.get('mae', '—')}</div><div class="lbl">MAE</div></div>
          <div class="kpi"><div class="val">{best_result.get('cv_mean', '—')}</div><div class="lbl">CV Mean</div></div>
        </div>
        """

    # XAI charts
    xai_pairs = [
        ("feature_importance", "Feature Importance"),
        ("shap_summary", "SHAP Feature Importance"),
        ("permutation_importance", "Permutation Importance"),
        ("learning_curve", "Learning Curve"),
        ("confusion_matrix", "Confusion Matrix"),
        ("roc_curve", "ROC Curve"),
        ("precision_recall", "Precision-Recall Curve"),
        ("residuals", "Residuals & Actual vs Predicted"),
    ]
    xai_html = ""
    for i in range(0, len(xai_pairs), 2):
        row_html = '<div class="graph-row">'
        for name, cap in xai_pairs[i:i+2]:
            b64 = xai_graphs.get(name, "")
            if b64:
                row_html += f'<div class="graph-cell">{_img(b64, cap)}</div>'
        row_html += "</div>"
        xai_html += row_html

    # Feature importance table
    fi_html = ""
    if fi_df is not None and not fi_df.empty:
        fi_html = "<h3>Top Feature Importances</h3>" + _table_html(fi_df.head(15))

    best_params = best_result.get("best_params")
    params_html = ""
    if best_params:
        params_str = json.dumps(best_params, indent=2)
        params_html = f"<h3>Tuned Hyperparameters</h3><pre>{params_str}</pre>"

    sections += f"""
    <div class="section">
      <h2>7 — Best Model & Explainability</h2>
      <div class="model-winner">
        <div class="name">🏆 {best_name}</div>
        <div class="score">
          Selected as best model based on highest {metric.upper()} on held-out test set
          {'· Optuna-tuned ✓' if best_result.get("tuned") else ""}
        </div>
      </div>
      {best_metrics_html}
      {params_html}
      {xai_html}
      {fi_html}
    </div>
    """

    # ── 8. Business Recommendations ──────────────────────────────────────────
    recs = _generate_business_recommendations(
        problem_type, best_name, best_result, problem_info,
        dataset_summary, fe_result
    )
    recs_html = "".join(f'<div class="insight {r["cls"]}">{r["text"]}</div>' for r in recs)

    sections += f"""
    <div class="section">
      <h2>8 — Business Recommendations</h2>
      {recs_html}
    </div>
    """

    # ── 9. Limitations & Future Work ─────────────────────────────────────────
    limitations = _generate_limitations(problem_type, dataset_summary, fe_result, best_result)
    lim_html = "".join(f'<div class="insight warn">{l}</div>' for l in limitations["limitations"])
    fut_html = "".join(f'<div class="insight good">{f}</div>' for f in limitations["future"])

    sections += f"""
    <div class="section">
      <h2>9 — Limitations & Future Improvements</h2>
      <h3>⚠️ Known Limitations</h3>
      {lim_html}
      <h3 style="margin-top:18px">🚀 Recommended Next Steps</h3>
      {fut_html}
    </div>
    """

    # ── Assemble full HTML ─────────────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>AI ML Model Report — {filename}</title>
  {MODEL_CSS}
</head>
<body>
  {cover}
  {toc}
  <div class="container">
    {sections}
  </div>
  <footer>
    AI Universal EDA Generator · Model Report · Generated {now} ·
    Best Model: {best_name} · Problem: {ptype} · Target: {target_col}
  </footer>
</body>
</html>"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return html


def _generate_business_recommendations(
    problem_type, best_name, best_result, problem_info,
    dataset_summary, fe_result
) -> list[dict]:
    recs = []
    is_imbalanced = problem_info.get("is_imbalanced", False)
    metric = problem_info.get("metric", "")

    # Model performance recs
    if problem_type == "classification":
        acc = best_result.get("accuracy", 0) or 0
        f1  = best_result.get("f1", 0) or 0
        auc = best_result.get("auc", 0) or 0
        if acc >= 0.95:
            recs.append({"cls": "good", "text": f"✅ <strong>Excellent accuracy ({acc:.1%})</strong> — {best_name} is production-ready. Implement monitoring for data drift."})
        elif acc >= 0.80:
            recs.append({"cls": "good", "text": f"✅ <strong>Good accuracy ({acc:.1%})</strong> — Model is suitable for staging deployment. Monitor edge cases."})
        else:
            recs.append({"cls": "warn", "text": f"⚠️ <strong>Moderate accuracy ({acc:.1%})</strong> — Consider collecting more data or engineering additional domain-specific features."})
        if is_imbalanced:
            recs.append({"cls": "warn", "text": "⚖️ <strong>Imbalanced dataset</strong> — Use F1/AUC as business KPI, not raw accuracy. Evaluate precision-recall trade-off for your deployment threshold."})
    else:
        r2 = best_result.get("r2", 0) or 0
        if r2 >= 0.90:
            recs.append({"cls": "good", "text": f"✅ <strong>High R² ({r2:.3f})</strong> — Strong predictive power. Suitable for production regression use cases."})
        elif r2 >= 0.70:
            recs.append({"cls": "good", "text": f"✅ <strong>Reasonable R² ({r2:.3f})</strong> — Model explains most variance. Review residual plots before deployment."})
        else:
            recs.append({"cls": "warn", "text": f"⚠️ <strong>Low R² ({r2:.3f})</strong> — Model explains limited variance. Consider adding more features or non-linear transformations."})

    # Feature engineering recs
    new_feats = fe_result.get("new_features", [])
    if new_feats:
        recs.append({"cls": "blue" if True else "good", "text": f"🛠 <strong>Engineered features</strong> ({len(new_feats)} created) contributed to model performance. Log-transforms and datetime extractions are most impactful."})

    # Data quality
    miss_pct = dataset_summary.get("missing_pct", 0)
    if miss_pct > 10:
        recs.append({"cls": "warn", "text": f"📋 <strong>Data quality</strong> — Original dataset had {miss_pct}% missing values. Investigate upstream data pipelines to reduce missingness at source."})

    # Deployment
    recs.append({"cls": "good", "text": f"🚀 <strong>Deployment</strong> — Save <code>best_model.pkl</code> + <code>feature_pipeline.pkl</code> together. Always apply the same pipeline to new data before prediction."})
    recs.append({"cls": "good", "text": "📊 <strong>Model Monitoring</strong> — Schedule weekly performance checks. Retrain when accuracy drops >5% from baseline or data distribution shifts significantly."})

    return recs


def _generate_limitations(problem_type, dataset_summary, fe_result, best_result) -> dict:
    limitations = []
    future = []

    limitations.append("🔍 <strong>AutoML approximation</strong> — Hyperparameter search covers a predefined grid. Manual expert tuning may yield further improvements.")
    limitations.append("📦 <strong>Feature scope</strong> — Text columns and very high-cardinality categoricals were excluded. Domain-specific NLP or embedding-based features may improve performance.")

    if dataset_summary.get("n_rows", 0) < 1000:
        limitations.append("⚠️ <strong>Small dataset</strong> — Fewer than 1,000 rows. Model estimates may have high variance; interpret cross-validation scores with caution.")

    if not best_result.get("tuned"):
        limitations.append("⚙️ <strong>No Optuna tuning applied</strong> — The best model was not tuned. Consider running hyperparameter tuning with more trials.")

    limitations.append("🌍 <strong>Generalisability</strong> — Model was trained on one snapshot of data. Performance may degrade over time as data distributions shift (concept drift).")

    # Future improvements
    future.append("✨ <strong>Deep Learning</strong> — For large datasets (>50K rows), consider neural network architectures (TabNet, FT-Transformer) which may outperform gradient boosting.")
    future.append("🔁 <strong>Stacking/Blending</strong> — Combine predictions of top-3 models via a meta-learner to potentially improve performance by 1–3%.")
    future.append("📈 <strong>Larger hyperparameter search</strong> — Increase Optuna n_trials from 20 to 100+ with a dedicated compute resource.")
    future.append("🧩 <strong>Feature interactions</strong> — Add polynomial features or manual interaction terms identified by domain experts.")
    future.append("📊 <strong>Calibration</strong> — For classification, apply Platt scaling or isotonic regression to calibrate predicted probabilities for better decision thresholds.")
    future.append("🔄 <strong>Continuous retraining</strong> — Set up an MLOps pipeline with automated retraining triggers based on data drift detection (e.g. Evidently AI).")

    return {"limitations": limitations, "future": future}


# ─── PDF report ───────────────────────────────────────────────────────────────

def generate_pdf_model_report(
    filename: str,
    dataset_summary: dict,
    cleaning_summary: dict,
    problem_info: dict,
    target_col: str,
    leaderboard_df: pd.DataFrame,
    best_result: dict,
    xai_graphs: dict,
    fi_df: Optional[pd.DataFrame],
    output_path: str,
):
    """Compact PDF using ReportLab. Degrades gracefully if not installed."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                        TableStyle, Image as RLImage, HRFlowable, PageBreak)
        from reportlab.lib.enums import TA_CENTER
    except ImportError:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    BLUE = colors.HexColor("#0D47A1")
    GREEN = colors.HexColor("#388E3C")
    LIGHT = colors.HexColor("#E3F2FD")
    GOLD  = colors.HexColor("#FFF8E1")

    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=20, textColor=BLUE, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, textColor=BLUE, spaceBefore=16, spaceAfter=6)
    h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontSize=10, textColor=colors.HexColor("#37474F"), spaceBefore=10, spaceAfter=4)
    body = styles["BodyText"]

    story = []
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    problem_type = problem_info.get("type", "unknown")
    best_name = best_result.get("model_name", "—")
    metric = problem_info.get("metric", "")

    # Cover
    story.append(Paragraph("🤖 AI ML Model Report", h1))
    story.append(Paragraph(f"<b>Dataset:</b> {filename}  |  <b>Generated:</b> {now}", body))
    story.append(Paragraph(f"<b>Problem:</b> {problem_type.title()}  |  <b>Target:</b> {target_col}  |  <b>Best Model:</b> {best_name}", body))
    story.append(HRFlowable(width="100%", thickness=2, color=BLUE, spaceAfter=14))

    def _kpi_table(rows: list[tuple]) -> Table:
        data = [["Metric", "Value"]] + [[str(k), str(v)] for k, v in rows]
        t = Table(data, colWidths=[8*cm, 8*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), BLUE), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTSIZE", (0,0), (-1,-1), 9), ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT]),
        ]))
        return t

    # Dataset Summary
    story.append(Paragraph("1 — Dataset Summary", h2))
    story.append(_kpi_table([
        ("Rows", f"{dataset_summary.get('n_rows',0):,}"),
        ("Columns", dataset_summary.get('n_cols', 0)),
        ("Memory", f"{dataset_summary.get('memory_mb',0):.1f} MB"),
        ("Missing %", f"{dataset_summary.get('missing_pct',0)}%"),
        ("Duplicates %", f"{dataset_summary.get('duplicate_pct',0)}%"),
    ]))
    story.append(Spacer(1, 10))

    # Cleaning
    story.append(Paragraph("2 — Data Cleaning", h2))
    c_orig = cleaning_summary.get("original_shape", (0,0))
    c_clean = cleaning_summary.get("cleaned_shape", (0,0))
    story.append(_kpi_table([
        ("Before", f"{c_orig[0]:,} rows × {c_orig[1]} cols"),
        ("After",  f"{c_clean[0]:,} rows × {c_clean[1]} cols"),
        ("Rows removed", cleaning_summary.get("rows_removed", 0)),
        ("Cols removed", cleaning_summary.get("cols_removed", 0)),
        ("Total actions", cleaning_summary.get("total_actions", 0)),
        ("Missing: before→after", f"{cleaning_summary.get('missing_before',0)} → {cleaning_summary.get('missing_after',0)}"),
    ]))
    story.append(Spacer(1, 10))

    # Problem & Model
    story.append(Paragraph("3 — Problem & Best Model", h2))
    story.append(_kpi_table([
        ("Problem Type", problem_type.title()),
        ("Target Column", target_col),
        ("Primary Metric", metric.upper() if metric else "—"),
        ("Best Model", best_name),
        ("Optuna Tuned", "✓ Yes" if best_result.get("tuned") else "No"),
    ]))
    story.append(Spacer(1, 10))

    # Best model metrics
    story.append(Paragraph("4 — Best Model Metrics", h2))
    if problem_type == "classification":
        metric_rows = [
            ("Accuracy",  best_result.get("accuracy", "—")),
            ("F1 Score",  best_result.get("f1", "—")),
            ("ROC-AUC",   best_result.get("auc", "—")),
            ("Precision", best_result.get("precision", "—")),
            ("Recall",    best_result.get("recall", "—")),
            ("CV Mean",   best_result.get("cv_mean", "—")),
        ]
    else:
        metric_rows = [
            ("R²",     best_result.get("r2", "—")),
            ("RMSE",   best_result.get("rmse", "—")),
            ("MAE",    best_result.get("mae", "—")),
            ("CV Mean",best_result.get("cv_mean", "—")),
        ]
    story.append(_kpi_table(metric_rows))
    story.append(Spacer(1, 10))

    # Leaderboard
    story.append(PageBreak())
    story.append(Paragraph("5 — Model Leaderboard", h2))
    if leaderboard_df is not None and not leaderboard_df.empty:
        lb_sub = leaderboard_df.head(12)
        lb_data = [list(lb_sub.columns)] + [list(row) for _, row in lb_sub.iterrows()]
        lb_table = Table(lb_data, repeatRows=1)
        lb_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), BLUE), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTSIZE", (0,0), (-1,-1), 8), ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT]),
            ("BACKGROUND", (0,1), (-1,1), colors.HexColor("#E8F5E9")),  # best row
        ]))
        story.append(lb_table)
    story.append(Spacer(1, 12))

    # Key XAI charts
    for graph_key, caption in [("feature_importance","Feature Importance"),
                                ("confusion_matrix","Confusion Matrix"),
                                ("roc_curve","ROC Curve"),
                                ("residuals","Residuals")]:
        b64 = xai_graphs.get(graph_key, "")
        if b64:
            story.append(Paragraph(caption, h3))
            img_bytes = base64.b64decode(b64)
            img_buf = io.BytesIO(img_bytes)
            try:
                ri = RLImage(img_buf, width=15*cm, height=7.5*cm)
                story.append(ri)
                story.append(Spacer(1, 8))
            except Exception:
                pass

    # Feature importance table
    if fi_df is not None and not fi_df.empty:
        story.append(Paragraph("Top Feature Importances", h3))
        fi_sub = fi_df.head(10)
        fi_data = [["Feature", "Importance"]] + [[r["feature"], f"{r['importance']:.6f}"] for _, r in fi_sub.iterrows()]
        fi_tbl = Table(fi_data)
        fi_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), BLUE), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("FONTSIZE", (0,0), (-1,-1), 8), ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
        ]))
        story.append(fi_tbl)

    doc.build(story)
