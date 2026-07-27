"""
streamlit_app.py  AI Data Science Automation Platform
Full 12-Phase Pipeline: EDA  Cleaning  Features  ML  Explainability  Report  Predict
Run with: streamlit run streamlit_app.py
"""

from __future__ import annotations

import os, sys, io, time, datetime, traceback, warnings, json, hashlib, re
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(__file__)
LOGO_PATH = os.path.join(BASE_DIR, "assets", "logo.svg")

st.set_page_config(
    page_title="AI Data Science Platform",
    page_icon=LOGO_PATH,
    layout="wide",
    initial_sidebar_state="expanded",
)

import config
from utils.logger import EDALogger
from utils.helpers import memory_usage_mb, infer_column_roles
from utils.data_loading import read_csv_bytes


PIPELINE_RESULT_KEYS = [
    "eda_result", "clean_result", "target_result", "fe_result",
    "training_result", "best_result", "xai_graphs",
]


def reset_pipeline_state(from_phase: str = "dataset") -> None:
    """Invalidate results downstream of a changed dataset or pipeline phase."""
    downstream = {
        "dataset": PIPELINE_RESULT_KEYS,
        "cleaning": ["target_result", "fe_result", "training_result", "best_result", "xai_graphs"],
        "target": ["fe_result", "training_result", "best_result", "xai_graphs"],
        "features": ["training_result", "best_result", "xai_graphs"],
        "training": ["best_result", "xai_graphs"],
    }
    for key in downstream.get(from_phase, []):
        st.session_state[key] = None


def dataset_fingerprint(content: bytes, filename: str, sheet: str | None) -> str:
    digest = hashlib.sha256()
    digest.update(content)
    digest.update(filename.encode("utf-8", errors="replace"))
    digest.update((sheet or "").encode("utf-8", errors="replace"))
    return digest.hexdigest()


def current_output_dir() -> str:
    """Return the artifact directory scoped to the active dataset/session."""
    return st.session_state.get("output_dir") or config.OUTPUT_DIR


ILLEGAL_EXCEL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


def export_dataframe(df: pd.DataFrame, stem: str) -> tuple[bytes, str, str]:
    """Export safely to XLSX, or CSV when Excel's size limits are exceeded."""
    if len(df) > 1_048_575 or len(df.columns) > 16_384:
        return (
            df.to_csv(index=False).encode("utf-8-sig"),
            f"{stem}.csv",
            "text/csv",
        )

    safe = df.copy()
    safe.columns = [ILLEGAL_EXCEL_CHARS.sub("", str(col)) for col in safe.columns]
    for col in safe.columns:
        if (pd.api.types.is_object_dtype(safe[col].dtype)
                or pd.api.types.is_string_dtype(safe[col].dtype)):
            safe[col] = safe[col].map(
                lambda value: ILLEGAL_EXCEL_CHARS.sub("", value)
                if isinstance(value, str) else value
            )
    buffer = io.BytesIO()
    safe.to_excel(buffer, index=False)
    return (
        buffer.getvalue(),
        f"{stem}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


#  Helpers 

@st.cache_data(show_spinner=False)
def load_data(content: bytes, filename: str, sheet: str | None) -> pd.DataFrame:
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(content), sheet_name=sheet or 0)
    else:
        df = read_csv_bytes(content)
    # Replace common placeholder strings that break Arrow serialization
    df = df.replace({"-": None, "N/A": None, "n/a": None, "NA": None})
    if df.shape[1] == 0:
        raise ValueError("The uploaded file has no columns.")
    if df.shape[0] == 0:
        raise ValueError("The uploaded file contains headers but no data rows.")
    return df


def get_excel_sheets(content: bytes, filename: str) -> list[str]:
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".xlsx", ".xls"):
        return []
    try:
        xf = pd.ExcelFile(io.BytesIO(content))
        return xf.sheet_names
    except Exception:
        return []


def apply_theme(theme_name: str):
    theme = config.THEMES.get(theme_name, config.THEMES["Corporate"])
    st.markdown(f"""
    <style>
    .stApp {{ background-color: {theme['bg']}; color: {theme['text']}; }}
    .stSidebar {{ background-color: {theme['bg']}; }}
    h1, h2, h3 {{ color: {theme['accent']}; }}
    .metric-card {{
        background: {theme['bg']};
        border: 1px solid {theme['accent']}33;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }}
    .phase-badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        background: {theme['accent']}22;
        color: {theme['accent']};
        margin: 2px;
    }}
    .winner-box {{
        background: linear-gradient(90deg,#E8F5E9,#F1F8E9);
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 20px 28px;
        margin: 12px 0;
    }}
    </style>
    """, unsafe_allow_html=True)


def metric_card(label: str, value: str, delta: str = ""):
    st.markdown(f"""
    <div class="metric-card">
        <p style="margin:0;font-size:0.8rem;opacity:0.7">{label}</p>
        <p style="margin:4px 0;font-size:1.6rem;font-weight:700">{value}</p>
        <p style="margin:0;font-size:0.75rem;opacity:0.6">{delta}</p>
    </div>
    """, unsafe_allow_html=True)


def display_b64_image(b64: str, caption: str = ""):
    if b64:
        st.image(f"data:image/png;base64,{b64}", caption=caption, width="stretch")


def phase_header(num: int, title: str, icon: str = ""):
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin:20px 0 10px">
        <div style="background:#1976D2;color:white;border-radius:50%;
                    width:36px;height:36px;display:flex;align-items:center;
                    justify-content:center;font-weight:700;font-size:0.9rem;flex-shrink:0">{num}</div>
        <h2 style="margin:0">{title}</h2>
    </div>
    """, unsafe_allow_html=True)


#  Phase 1: EDA Pipeline 

def run_eda(df, filename, logger, progress, log_container):
    import analysis
    import visualization as viz
    import insights as ins_mod

    output_dir = current_output_dir()
    graphs_dir = os.path.join(output_dir, "graphs")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)

    result = {}
    result["artifact_warnings"] = []
    graphs = {}

    def tick(pct, msg):
        progress.progress(pct, text=msg)
        logger.info(msg)
        log_container.text_area("Live Log", logger.get_log_text(), height=150, label_visibility="collapsed")

    tick(0.03, "Analysing dataset structure ")
    summary = analysis.dataset_summary(df)
    result["summary"] = summary
    result["column_profile"] = analysis.detailed_column_profile(df, summary)

    tick(0.10, "Analysing missing values ")
    miss_df = analysis.missing_analysis(df)
    result["miss_df"] = miss_df
    graphs["missing_bar"] = viz.plot_missing_bar(df, graphs_dir)
    graphs["missing_heatmap"] = viz.plot_missing_heatmap(df, graphs_dir)

    tick(0.16, "Checking duplicates ")
    dup_result = analysis.duplicate_analysis(df)
    result["dup_result"] = dup_result

    tick(0.22, "Computing numeric statistics ")
    num_stats = analysis.numeric_stats(df, summary["numeric_cols"])
    result["num_stats"] = num_stats

    tick(0.28, "Computing categorical statistics ")
    cat_stats = analysis.categorical_stats(df, summary["categorical_cols"])
    result["cat_stats"] = cat_stats

    tick(0.34, "Generating distribution plots ")
    dist_graphs = viz.plot_histograms(df, summary["numeric_cols"], graphs_dir)
    graphs.update(dist_graphs)

    tick(0.40, "Generating categorical plots ")
    cat_graphs = viz.plot_countplots(df, summary["categorical_cols"], graphs_dir)
    graphs.update(cat_graphs)

    tick(0.48, "Computing correlations ")
    corr_result = analysis.correlation_analysis(df, summary["numeric_cols"])
    result["corr_result"] = corr_result
    graphs["correlation_heatmap"] = viz.plot_correlation_heatmap(
        corr_result.get("pearson", pd.DataFrame()), graphs_dir)
    graphs["pairplot"] = viz.plot_pairplot(df, summary["numeric_cols"], summary["target_column"], graphs_dir)

    tick(0.55, "Detecting outliers ")
    outlier_result = analysis.outlier_analysis(df, summary["numeric_cols"])
    result["outlier_result"] = outlier_result
    graphs["outlier_boxplot"] = viz.plot_outlier_box(df, summary["numeric_cols"], graphs_dir)
    graphs["violin_plot"] = viz.plot_violin(df, summary["numeric_cols"], graphs_dir)

    tick(0.61, "Checking for time series ")
    if summary["datetime_cols"] and summary["numeric_cols"]:
        ts_graphs = viz.plot_time_series(df, summary["datetime_cols"], summary["numeric_cols"], graphs_dir)
        graphs.update(ts_graphs)

    tick(0.65, "Analysing target column ")
    if summary["target_column"]:
        graphs["target_distribution"] = viz.plot_target_distribution(
            df, summary["target_column"], summary["roles"], graphs_dir)

    tick(0.70, "Running statistical tests ")
    stat_results = analysis.statistical_tests(df, summary)
    result["stat_results"] = stat_results

    tick(0.74, "Computing VIF ")
    vif_df = analysis.vif_analysis(df, summary["numeric_cols"])
    result["vif_df"] = vif_df

    tick(0.78, "Generating feature engineering suggestions ")
    fe_suggestions = analysis.feature_engineering_suggestions(df, summary, corr_result, outlier_result)
    result["fe_suggestions"] = fe_suggestions

    tick(0.81, "Generating business insights ")
    biz_insights = analysis.business_insights(df, summary, corr_result, outlier_result, vif_df)
    result["biz_insights"] = biz_insights

    tick(0.84, "Writing markdown commentary ")
    md_intro      = ins_mod.intro_markdown(filename, summary)
    md_missing    = ins_mod.missing_markdown(miss_df)
    md_duplicates = ins_mod.duplicate_markdown(dup_result)
    md_univariate = ins_mod.univariate_markdown(num_stats)
    md_correlation= ins_mod.correlation_markdown(corr_result)
    md_outliers   = ins_mod.outlier_markdown(outlier_result)
    md_stat_tests = ins_mod.statistical_tests_markdown(stat_results)
    md_fe         = ins_mod.feature_engineering_markdown(fe_suggestions)
    md_biz        = ins_mod.business_insights_markdown(biz_insights)
    md_summary    = ins_mod.final_summary_markdown(summary, fe_suggestions, biz_insights)

    tick(0.88, "Generating Jupyter Notebook ")
    try:
        import notebook_generator as nbgen
        nb = nbgen.build_notebook(
            filename=filename, summary=summary, miss_df=miss_df, dup_result=dup_result,
            num_stats=num_stats, cat_stats=cat_stats, corr_result=corr_result,
            outlier_result=outlier_result, stat_results=stat_results, vif_df=vif_df,
            fe_suggestions=fe_suggestions, biz_insights=biz_insights, graphs_dir=graphs_dir,
            md_intro=md_intro, md_missing=md_missing, md_duplicates=md_duplicates,
            md_univariate=md_univariate, md_correlation=md_correlation,
            md_outliers=md_outliers, md_stat_tests=md_stat_tests, md_fe=md_fe,
            md_biz=md_biz, md_summary=md_summary,
        )
        nb_path = os.path.join(output_dir, "EDA_Notebook.ipynb")
        nbgen.save_notebook(nb, nb_path)
        with open(nb_path, "rb") as f:
            result["notebook_bytes"] = f.read()
    except Exception as exc:
        result["artifact_warnings"].append(f"Notebook export skipped: {exc}")

    tick(0.92, "Generating HTML report ")
    try:
        import report_generator as rgen
        html_path = os.path.join(output_dir, "EDA_Report.html")
        rgen.generate_html_report(
            filename=filename, summary=summary, miss_df=miss_df, dup_result=dup_result,
            num_stats=num_stats, corr_result=corr_result, outlier_result=outlier_result,
            stat_results=stat_results, vif_df=vif_df, fe_suggestions=fe_suggestions,
            biz_insights=biz_insights, graphs=graphs, output_path=html_path,
        )
        with open(html_path, "rb") as f:
            result["html_bytes"] = f.read()
    except Exception as exc:
        rgen = None
        result["artifact_warnings"].append(f"HTML report export skipped: {exc}")

    tick(0.95, "Generating PDF report ")
    if rgen is not None:
        try:
            pdf_path = os.path.join(output_dir, "EDA_Report.pdf")
            rgen.generate_pdf_report(
                filename=filename, summary=summary, biz_insights=biz_insights,
                fe_suggestions=fe_suggestions, graphs=graphs, output_path=pdf_path,
            )
            if os.path.exists(pdf_path):
                with open(pdf_path, "rb") as f:
                    result["pdf_bytes"] = f.read()
        except Exception as exc:
            result["artifact_warnings"].append(f"PDF report export skipped: {exc}")

    tick(0.98, "Exporting cleaned dataset ")
    clean_df = analysis.generate_clean_dataset(df, summary)
    result["clean_bytes"], result["clean_filename"], result["clean_mime"] = export_dataframe(
        clean_df, "Cleaned_Data"
    )

    log_path = os.path.join(output_dir, "EDA_Log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(logger.get_log_text())
    with open(log_path, "rb") as f:
        result["log_bytes"] = f.read()

    result["graphs"] = graphs
    tick(1.0, "EDA complete!")
    return result


#  Display EDA Results 

def show_eda_results(result, df):
    summary      = result["summary"]
    miss_df      = result["miss_df"]
    num_stats    = result["num_stats"]
    cat_stats    = result.get("cat_stats", {})
    corr_result  = result["corr_result"]
    outlier_res  = result["outlier_result"]
    stat_results = result["stat_results"]
    vif_df       = result["vif_df"]
    graphs       = result["graphs"]

    for warning_message in result.get("artifact_warnings", []):
        st.warning(warning_message)

    # Downloads
    st.subheader("Download EDA Outputs")
    dl1, dl2, dl3, dl4, dl5 = st.columns(5)
    with dl1:
        if result.get("notebook_bytes"):
            st.download_button("Notebook", data=result["notebook_bytes"],
                               file_name="EDA_Notebook.ipynb", mime="application/json",
                               width="stretch")
    with dl2:
        if result.get("html_bytes"):
            st.download_button("HTML Report", data=result["html_bytes"],
                               file_name="EDA_Report.html", mime="text/html",
                               width="stretch")
    with dl3:
        if result.get("pdf_bytes"):
            st.download_button("PDF Report", data=result["pdf_bytes"],
                               file_name="EDA_Report.pdf", mime="application/pdf",
                               width="stretch")
    with dl4:
        st.download_button("Cleaned Data", data=result["clean_bytes"],
                           file_name=result.get("clean_filename", "Cleaned_Data.xlsx"),
                           mime=result.get("clean_mime", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                           width="stretch")
    with dl5:
        st.download_button("Log", data=result["log_bytes"],
                           file_name="EDA_Log.txt", mime="text/plain",
                           width="stretch")

    st.divider()
    tabs = st.tabs([
        "Summary", "Missing", "Distributions",
        "Correlation", "Outliers", "Categorical",
        "Stat Tests", "Insights", "Features"
    ])

    with tabs[0]:
        st.subheader("Dataset Summary")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        for col, lbl, val in [
            (c1, "Rows",       f"{summary['n_rows']:,}"),
            (c2, "Columns",    str(summary['n_cols'])),
            (c3, "Missing",    f"{summary['missing_pct']}%"),
            (c4, "Duplicates", f"{summary['duplicate_pct']}%"),
            (c5, "Memory",     f"{summary['memory_mb']} MB"),
            (c6, "Target",     summary['target_column'] or ""),
        ]:
            with col: metric_card(lbl, val)

        st.subheader("Column Roles")
        roles_df = pd.DataFrame(
            [(col, role) for col, role in summary["roles"].items()],
            columns=["Column", "Role"]
        )
        st.dataframe(roles_df, width="stretch", height=280)

        if not num_stats.empty:
            st.subheader("Numeric Statistics")
            st.dataframe(num_stats, width="stretch")

    with tabs[1]:
        if miss_df.empty:
            st.success("No missing values.")
        else:
            st.dataframe(miss_df.reset_index().rename(columns={"index": "Column"}),
                         width="stretch")
            display_b64_image(graphs.get("missing_bar"), "Missing Values per Column")
            display_b64_image(graphs.get("missing_heatmap"), "Missing Value Pattern")

    with tabs[2]:
        dist_keys = [k for k in graphs if k.startswith("dist_")]
        if not dist_keys:
            st.info("No numeric columns found.")
        for k in dist_keys[:15]:
            display_b64_image(graphs[k], k.replace("dist_", ""))

    with tabs[3]:
        display_b64_image(graphs.get("correlation_heatmap"), "Pearson Correlation Heatmap")
        display_b64_image(graphs.get("pairplot"), "Pairplot")
        if corr_result.get("high_pairs"):
            hcp = pd.DataFrame(corr_result["high_pairs"], columns=["Feature A", "Feature B", "Pearson r"])
            st.subheader("Highly Correlated Pairs")
            st.dataframe(hcp, width="stretch")
        if not vif_df.empty:
            st.subheader("VIF (Multicollinearity)")
            st.dataframe(vif_df, width="stretch")

    with tabs[4]:
        display_b64_image(graphs.get("outlier_boxplot"), "Box Plot")
        display_b64_image(graphs.get("violin_plot"), "Violin Plot")
        per_col = outlier_res.get("per_column", {})
        if per_col:
            iq_df = pd.DataFrame(
                [(c, v["iqr_outliers"], v["iqr_pct"], v["zscore_outliers"], v["zscore_pct"])
                 for c, v in per_col.items()],
                columns=["Column", "IQR Outliers", "IQR %", "Z-score Outliers", "Z-score %"]
            ).sort_values("IQR %", ascending=False)
            st.dataframe(iq_df, width="stretch")

    with tabs[5]:
        cat_keys = [k for k in graphs if k.startswith("cat_")]
        if not cat_keys:
            st.info("No categorical columns found.")
        for k in cat_keys[:10]:
            display_b64_image(graphs[k], k.replace("cat_", ""))
        display_b64_image(graphs.get("target_distribution"), "Target Distribution")

    with tabs[6]:
        normality = stat_results.get("normality", {})
        if normality:
            st.subheader("Normality Tests")
            norm_df = pd.DataFrame(normality).T.reset_index().rename(columns={"index": "Column"})
            st.dataframe(norm_df, width="stretch")
        chi2 = stat_results.get("chi_square", [])
        if chi2:
            st.subheader("Chi-Square Tests")
            st.dataframe(pd.DataFrame(chi2), width="stretch")

    with tabs[7]:
        biz = result.get("biz_insights", [])
        if not biz:
            st.success("No critical data quality issues detected.")
        for ins_item in biz:
            st.markdown(ins_item)

    with tabs[8]:
        for sug in result.get("fe_suggestions", []):
            st.markdown(f"- {sug}")

    with st.expander("Detailed EDA - Column Profile", expanded=False):
        profile_df = result.get("column_profile", pd.DataFrame())
        if profile_df.empty:
            st.info("Detailed column profile is not available. Re-run EDA to generate it.")
        else:
            st.dataframe(profile_df, width="stretch", height=420)


#  Phase 2: Data Cleaning UI 

def run_cleaning_phase(df: pd.DataFrame) -> dict:
    # Streamlit can hot-reload this UI file while retaining an older imported
    # cleaning module in sys.modules. Reload it so the UI options and function
    # signature always come from the same version of the source code.
    import importlib
    import cleaning as cleaning_module

    cleaning_module = importlib.reload(cleaning_module)
    clean_dataset = cleaning_module.clean_dataset
    audit_to_dataframe = cleaning_module.audit_to_dataframe
    cleaning_summary = cleaning_module.cleaning_summary

    phase_header(2, "Intelligent Data Cleaning", "")

    with st.expander("Cleaning Options", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            fix_delimited = st.checkbox("Split merged delimited rows", value=True,
                                         help="Detects pipe, semicolon, and tab packed records.")
            fix_shifted_fields = st.checkbox("Repair common shifted fields", value=True,
                                              help="Applies semantic repairs only when matching columns exist.")
            fix_null_str  = st.checkbox("Replace null strings (na, none, ?)", value=True)
            fix_whitespace= st.checkbox("Trim extra whitespace", value=True)
            fix_dup_rows  = st.checkbox("Remove duplicate rows", value=True)
            fix_dup_cols  = st.checkbox("Remove duplicate columns", value=True)
        with c2:
            fix_constants = st.checkbox("Drop constant columns", value=True)
            fix_dtypes    = st.checkbox("Fix wrong data types", value=True)
            fix_mixed     = st.checkbox("Fix mixed dtypes", value=True)
            fix_dates     = st.checkbox("Standardise date formatting", value=True)
        with c3:
            fix_inf    = st.checkbox("Replace infinite values", value=True)
            fix_missing= st.checkbox("Impute missing values", value=False,
                                      help="Off by default to avoid inventing missing IDs or names in exports.")
            fix_out    = st.checkbox("Cap outliers (Winsorize)", value=False,
                                     help="Off by default to preserve legitimate extreme source values.")
            fix_rare   = st.checkbox("Group rare categories", value=False,
                                     help="Use for modelling only; it can replace valid uncommon values with Other.")

        c4, c5 = st.columns(2)
        with c4:
            outlier_method = st.radio("Outlier method", ["cap", "remove"], horizontal=True)
        with c5:
            rare_threshold = st.slider("Rare category threshold", 0.001, 0.05, 0.01, 0.001)

    run_clean = st.button("Run Cleaning", type="primary", width="stretch")

    if not run_clean:
        return {}

    with st.spinner("Cleaning dataset "):
        cleaned_df, audit = clean_dataset(
            df,
            fix_delimited=fix_delimited,
            fix_shifted_fields=fix_shifted_fields,
            fix_null_str=fix_null_str, fix_whitespace=fix_whitespace,
            fix_dup_rows=fix_dup_rows, fix_dup_cols=fix_dup_cols,
            fix_constants=fix_constants, fix_dtypes=fix_dtypes,
            fix_mixed=fix_mixed, fix_dates=fix_dates, fix_inf=fix_inf,
            fix_missing=fix_missing, fix_out=fix_out, fix_rare=fix_rare,
            outlier_method=outlier_method, rare_threshold=rare_threshold,
        )
        clean_sum = cleaning_summary(df, cleaned_df, audit)
        audit_df  = audit_to_dataframe(audit)

    st.success(f"Cleaning complete! {clean_sum['total_actions']} actions applied.")

    cm1, cm2, cm3, cm4 = st.columns(4)
    with cm1: metric_card("Original Shape", f"{df.shape[0]}{df.shape[1]}")
    with cm2: metric_card("Cleaned Shape",  f"{cleaned_df.shape[0]}{cleaned_df.shape[1]}")
    with cm3: metric_card("Rows Removed",   str(clean_sum['rows_removed']))
    with cm4: metric_card("Missing Fixed",
                          f"{clean_sum['missing_before']}  {clean_sum['missing_after']}")

    if not audit_df.empty:
        st.subheader("Audit Trail")
        st.dataframe(audit_df, width="stretch")

    clean_bytes, clean_filename, clean_mime = export_dataframe(cleaned_df, "Cleaned_Data")

    st.download_button(f"Download {clean_filename}", data=clean_bytes,
                       file_name=clean_filename,
                       mime=clean_mime,
                       width="stretch")

    st.subheader("Preview Cleaned Dataset")
    st.dataframe(cleaned_df.head(50), width="stretch")

    return {"cleaned_df": cleaned_df, "audit": audit, "clean_summary": clean_sum}


#  Phase 3: Feature Engineering UI 

def run_feature_engineering_phase(df: pd.DataFrame, target_col: str | None) -> dict:
    from feature_engineering import run_feature_engineering

    phase_header(4, "Automatic Feature Engineering", "")

    with st.expander("Feature Engineering Options", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            scale_method   = st.selectbox("Scaling method", ["standard", "minmax"], index=0)
            apply_log      = st.checkbox("Log-transform skewed numeric features", value=True)
            apply_datetime = st.checkbox("Extract datetime features", value=True)
        with c2:
            apply_low_var  = st.checkbox("Remove low-variance features", value=True)
            var_threshold  = st.slider("Variance threshold", 0.0, 0.1, 0.01, 0.001)

    run_fe = st.button("Run Feature Engineering", type="primary", width="stretch")
    if not run_fe:
        return {}

    with st.spinner("Engineering features "):
        fe_result = run_feature_engineering(
            df, target_col=target_col,
            scale_method=scale_method, apply_log=apply_log,
            apply_datetime=apply_datetime,
            apply_low_variance_removal=apply_low_var,
            variance_threshold=var_threshold,
            output_dir=current_output_dir(),
        )

    if fe_result.get("X_transformed") is None:
        st.warning("Feature engineering produced no numeric matrix. Check your data.")
        return {}

    st.success(f"Feature engineering complete! {fe_result['X_transformed'].shape[1]} features ready.")

    fe1, fe2, fe3, fe4 = st.columns(4)
    with fe1: metric_card("Input Features",
                          str(len(fe_result["roles"].get("numeric", []))
                              + len(fe_result["roles"].get("categorical_low", []))
                              + len(fe_result["roles"].get("categorical_high", []))))
    with fe2: metric_card("Output Features",   str(fe_result["X_transformed"].shape[1]))
    with fe3: metric_card("New Features",      str(len(fe_result["new_features"])))
    with fe4: metric_card("Removed (low var)", str(len(fe_result["removed_low_var"])))

    with st.expander("Detected Column Roles"):
        roles = fe_result["roles"]
        for role, cols in roles.items():
            if cols:
                st.markdown(f"**{role.title()}** ({len(cols)}): "
                            + ", ".join(f"`{c}`" for c in cols))

    if fe_result["new_features"]:
        st.info("New engineered features: "
                + ", ".join(f"`{f}`" for f in fe_result["new_features"]))

    if fe_result["removed_low_var"]:
        st.info("Removed low-variance: "
                + ", ".join(f"`{f}`" for f in fe_result["removed_low_var"]))

    return fe_result


#  Phase 4 & 5: Target Detection + Problem Type 

def run_target_detection_phase(df: pd.DataFrame) -> dict:
    from target_detection import suggest_target_columns, detect_problem_type

    phase_header(3, "Target Detection & Problem Type", "")

    st.subheader("Step 1: Select Target Column")

    candidates = suggest_target_columns(df)
    cand_df = pd.DataFrame(candidates[:10])
    st.info("AI-suggested target columns (ranked by score):")
    st.dataframe(cand_df[["column", "score", "dtype", "n_unique", "missing_pct", "reasons"]],
                 width="stretch")

    col_options = ["-- No Target (Clustering) --"] + list(df.columns)
    default_idx = 0
    if candidates:
        best_col = candidates[0]["column"]
        if best_col in col_options:
            default_idx = col_options.index(best_col)

    selected   = st.selectbox("Select target column:", col_options, index=default_idx)
    target_col = None if selected == "-- No Target (Clustering) --" else selected

    if target_col is None:
        problem_info = {
            "type": "clustering",
            "metric": "silhouette",
            "rationale": "No target selected  unsupervised clustering",
            "n_classes": None,
            "class_distribution": None,
        }
    else:
        problem_info = detect_problem_type(df, target_col)

    ptype = problem_info["type"]
    ICONS = {"classification": "", "regression": "", "clustering": "", "time_series": ""}
    st.markdown(f"""
    <div style="background:#E3F2FD;border-radius:10px;padding:20px;margin:12px 0">
        <h3 style="margin:0">{ICONS.get(ptype,'')} Detected: <strong>{ptype.title()}</strong></h3>
        <p style="margin:8px 0 0;opacity:0.8">{problem_info.get('rationale','')}</p>
        <p style="margin:4px 0 0;font-size:0.85rem">Primary metric:
            <strong>{problem_info.get('metric','')}</strong></p>
    </div>
    """, unsafe_allow_html=True)

    if target_col and problem_info.get("class_distribution"):
        st.subheader("Class Distribution")
        dist    = problem_info["class_distribution"]
        dist_df = pd.DataFrame({"Class": list(dist.keys()), "Proportion": list(dist.values())})
        st.dataframe(dist_df, width="stretch")
        if problem_info.get("is_imbalanced"):
            st.warning("Imbalanced dataset detected! Using F1/ROC-AUC instead of accuracy.")

    if target_col and problem_info.get("mixed_currency"):
        units = ", ".join(problem_info.get("currency_units", []))
        st.error(
            f"Mixed currency target detected: {units}. Convert `Total_Payments` to one "
            "base currency before training; otherwise predictions have no valid unit."
        )

    return {"target_col": target_col, "problem_info": problem_info}


#  Lightweight model subsets 

LIGHT_CLASSIFIERS = ["Logistic Regression", "Decision Tree", "Random Forest",
                     "XGBoost", "LightGBM"]
LIGHT_REGRESSORS  = ["Linear Regression", "Ridge", "Random Forest",
                     "XGBoost", "LightGBM"]


def _filter_light_models(models: dict, light_names: list) -> dict:
    return {k: v for k, v in models.items() if k in light_names}


def _safe_stratify(y, problem_type: str, test_size: float = 0.2):
    """Return y only when both split partitions can contain every class."""
    if problem_type != "classification":
        return None
    vals, counts = np.unique(y, return_counts=True)
    n_test = max(1, int(np.ceil(len(y) * test_size)))
    n_train = len(y) - n_test
    if counts.min() < 2 or n_test < len(vals) or n_train < len(vals):
        return None
    return y


#  Phase 6 & 7: Model Training + Tuning 

def run_model_training_phase(df: pd.DataFrame, target_col: str | None,
                              problem_info: dict, fe_result: dict) -> dict:
    from model_training import (train_all_models, tune_best_models,
                                 get_classification_models, get_regression_models)
    from target_detection import prepare_Xy, coerce_numeric_like
    from feature_engineering import run_feature_engineering

    phase_header(6, "Train Multiple ML Models", "")

    problem_type  = problem_info["type"]
    is_binary     = problem_info.get("is_binary", True)
    is_imbalanced = problem_info.get("is_imbalanced", False)

    if problem_type not in {"classification", "regression", "clustering"}:
        st.error(
            f"Training for problem type `{problem_type}` is not supported by this pipeline. "
            "Choose a classification/regression target, or add a dedicated time-series workflow."
        )
        return {}

    if problem_type == "regression" and problem_info.get("mixed_currency"):
        units = ", ".join(problem_info.get("currency_units", []))
        st.error(
            f"Target `{target_col}` mixes currency units: {units}. Training on raw mixed "
            "amounts would produce predictions with no valid currency unit. Convert all "
            "target values to one declared base currency (for example INR or USD), then "
            "rerun Target Detection, Feature Engineering, and Training."
        )
        st.warning(
            "The `?` marker is an unknown/garbled currency symbol; it is not automatically "
            "treated as rupees. Exchange-rate conversion requires an explicit source currency "
            "and rate."
        )
        return {}

    st.markdown("""
    <div style="background:#FFF3E0;border-left:4px solid #FF9800;
                padding:12px 18px;border-radius:6px;margin-bottom:12px">
        <strong> Lightweight Mode</strong>  Enable this if your laptop is slow or has
        limited RAM. It trains only 5 fast models and skips heavy tuning.
    </div>
    """, unsafe_allow_html=True)

    light_mode = st.toggle("Lightweight Mode (faster, less RAM)", value=False)

    with st.expander("Training Options", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            if light_mode:
                cv_folds  = st.slider("Cross-validation folds", 2, 5, 3,
                                       help="Fewer folds = faster")
                test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
            else:
                cv_folds  = st.slider("Cross-validation folds", 3, 10, 5)
                test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
        with c2:
            if light_mode:
                run_tuning   = st.checkbox("Enable Hyperparameter Tuning (Optuna)",
                                            value=False,
                                            help="Disabled by default in Lightweight Mode")
                n_trials     = st.slider("Optuna trials per model", 3, 20, 5,
                                          disabled=not run_tuning)
                n_top        = st.slider("Models to tune (top N)", 1, 3, 1,
                                          disabled=not run_tuning)
                tune_timeout = st.slider("Timeout per model (sec)", 15, 120, 60,
                                          disabled=not run_tuning)
            else:
                run_tuning   = st.checkbox("Enable Hyperparameter Tuning (Optuna)", value=True)
                n_trials     = st.slider("Optuna trials per model", 5, 50, 20, 5,
                                          disabled=not run_tuning)
                n_top        = st.slider("Models to tune (top N)", 1, 5, 3,
                                          disabled=not run_tuning)
                tune_timeout = st.slider("Timeout per model (sec)", 30, 300, 120, 30,
                                          disabled=not run_tuning)

    if light_mode:
        names = LIGHT_CLASSIFIERS if problem_type == "classification" else LIGHT_REGRESSORS
        st.info(f"Lightweight: will train {len(names)} models  "
                + ", ".join(f"`{n}`" for n in names))
    else:
        st.info("Full mode: will train all available models (may take several minutes).")

    run_train = st.button("Start Training", type="primary", width="stretch")
    if not run_train:
        return {}

    #  Prepare X, y 
    if problem_type == "clustering":
        X_trans       = fe_result.get("X_transformed")
        y             = None
        feature_names = fe_result.get("feature_names", [])
        label_map     = None
        if X_trans is None:
            st.error("No feature matrix available for clustering.")
            return {}
        X_for_train = X_trans
    else:
        if target_col is None or target_col not in df.columns:
            st.error("Target column not found in dataset.")
            return {}
        try:
            X_raw, y, feature_names, label_map = prepare_Xy(df, target_col, problem_type)
            if problem_type == "classification":
                classes, class_counts = np.unique(y, return_counts=True)
                max_reasonable_classes = max(20, int(len(y) * 0.20))
                if len(classes) > max_reasonable_classes:
                    st.error(
                        f"Target `{target_col}` has {len(classes)} classes across {len(y)} rows. "
                        "This is too high-cardinality for reliable classification and is likely "
                        "an ID, name, or continuous value. Choose a categorical target such as "
                        "Course/Gender, or convert a numeric target to regression."
                    )
                    return {}
                if class_counts.min() < 2:
                    rare_count = int((class_counts < 2).sum())
                    st.error(
                        f"Target `{target_col}` has {rare_count} class(es) represented by only one row. "
                        "Each class needs at least two rows for a valid train/test split. Add examples, "
                        "merge rare target classes, or choose another target."
                    )
                    return {}
            if problem_type == "regression":
                parsed_target, _ = coerce_numeric_like(df[target_col])
                feature_df = df.loc[parsed_target.notna()].copy()
            else:
                feature_df = df.loc[df[target_col].notna()].copy()

            fe_target = fe_result.get("target_col")
            existing_X = fe_result.get("X_transformed")
            if (fe_target != target_col or existing_X is None
                    or existing_X.shape[0] != len(y)):
                st.info(
                    f"Refreshing feature engineering for target `{target_col}` and aligning valid target rows."
                )
                fe_result = run_feature_engineering(
                    feature_df,
                    target_col=target_col,
                    output_dir=current_output_dir(),
                )
                st.session_state.fe_result = fe_result
            X_trans = fe_result.get("X_transformed")
            if X_trans is not None and X_trans.shape[0] == len(y):
                X_for_train   = X_trans
                feature_names = fe_result.get("feature_names", feature_names)
            else:
                X_for_train = X_raw
            if target_col in feature_names:
                st.error(
                    f"Target column `{target_col}` is still present in training features. "
                    "Please rerun Feature Engineering after selecting the target."
                )
                return {}
            if (X_for_train is None or np.asarray(X_for_train).ndim != 2
                    or np.asarray(X_for_train).shape[1] == 0):
                st.error(
                    "No usable feature columns remain after excluding the target, IDs, constants, "
                    "and unsupported text. Add predictive columns or choose a different target."
                )
                return {}
            if len(y) < 5:
                st.error("At least five rows with a valid target are required for training.")
                return {}
        except Exception as e:
            st.error(f"Failed to prepare features: {e}")
            return {}

    #  Lightweight: patch model registries in-place 
    _mt = None
    if light_mode and problem_type != "clustering":
        import model_training as _mt
        _orig_cls = _mt.get_classification_models
        _orig_reg = _mt.get_regression_models

        def _light_cls():
            return _filter_light_models(_orig_cls(), LIGHT_CLASSIFIERS)

        def _light_reg():
            return _filter_light_models(_orig_reg(), LIGHT_REGRESSORS)

        _mt.get_classification_models = _light_cls
        _mt.get_regression_models     = _light_reg

    progress_bar = st.progress(0, text="Starting training ")
    status_area  = st.empty()
    os.makedirs(os.path.join(current_output_dir(), "models"), exist_ok=True)

    def progress_cb(done, total, msg):
        pct = done / max(total, 1)
        progress_bar.progress(pct, text=f"[{done}/{total}] {msg}")
        status_area.info(f"Training: {msg}")

    #  Patch train_test_split to handle rare classes 
    import sklearn.model_selection._split as _spl
    _orig_split = _spl.train_test_split

    def _safe_split(*arrays, **kwargs):
        if kwargs.get("stratify") is not None:
            kwargs["stratify"] = _safe_stratify(
                kwargs["stratify"], problem_type, kwargs.get("test_size", 0.2)
            )
        return _orig_split(*arrays, **kwargs)

    _spl.train_test_split = _safe_split

    import model_training as _mt2
    _mt2.train_test_split = _safe_split

    try:
        with st.spinner("Training models "):
            results = train_all_models(
                X=X_for_train, y=y,
                problem_type=problem_type,
                cv_folds=cv_folds,
                test_size=test_size,
                is_binary=is_binary,
                progress_cb=progress_cb,
                output_dir=current_output_dir(),
            )
    except Exception as e:
        st.error(f"Training failed: {e}")
        st.code(traceback.format_exc())
        return {}
    finally:
        _spl.train_test_split  = _orig_split
        _mt2.train_test_split  = _orig_split
        if light_mode and _mt is not None:
            _mt.get_classification_models = _orig_cls
            _mt.get_regression_models     = _orig_reg

    #  Tuning 
    if run_tuning and problem_type != "clustering":
        progress_bar.progress(0, text="Starting Optuna tuning ")
        try:
            with st.spinner("Tuning top models "):
                _mt2.train_test_split = _safe_split
                results = tune_best_models(
                    results=results, X=X_for_train, y=y,
                    problem_type=problem_type, is_binary=is_binary,
                    n_top=n_top, n_trials=n_trials, timeout=tune_timeout,
                    progress_cb=lambda done, total, msg: progress_bar.progress(
                        done / max(total, 1), text=f"Tuning [{done}/{total}] {msg}"),
                    output_dir=current_output_dir(),
                )
        except Exception as e:
            st.warning(f"Tuning skipped: {e}")
        finally:
            _mt2.train_test_split = _orig_split

    progress_bar.progress(1.0, text="Done!")
    status_area.success("All models trained!")

    successful = [r for r in results if not r.get("error")]
    failed     = [r for r in results if r.get("error")]
    st.success(f" {len(successful)} models trained. {len(failed)} failed/skipped.")
    if failed:
        with st.expander("Failed models"):
            for r in failed:
                st.text(f" {r['model_name']}: {r.get('error','unknown error')}")

    return {
        "results":       results,
        "X":             X_for_train,
        "y":             y,
        "feature_names": feature_names,
        "label_map":     label_map,
        "target_col":    target_col,
    }


#  Phase 8 & 9: Leaderboard + Best Model 

def run_leaderboard_phase(training_result: dict, problem_info: dict) -> dict:
    from model_selection import build_leaderboard, select_best_model, save_best_model

    phase_header(8, "Model Leaderboard & Best Model Selection", "")

    results       = training_result["results"]
    X             = training_result["X"]
    y             = training_result["y"]
    feature_names = training_result["feature_names"]
    label_map     = training_result["label_map"]
    problem_type  = problem_info["type"]
    is_binary     = problem_info.get("is_binary", True)
    is_imbalanced = problem_info.get("is_imbalanced", False)

    successful_results = [r for r in results if not r.get("error") and r.get("model") is not None]
    if not successful_results:
        st.error("No model trained successfully, so a leaderboard winner cannot be selected.")
        if results:
            with st.expander("Training errors", expanded=True):
                for result in results:
                    st.text(f"{result.get('model_name', 'Model')}: {result.get('error', 'Unknown error')}")
        return {}

    leaderboard = build_leaderboard(results, problem_type)

    st.subheader("Model Leaderboard")
    st.dataframe(
        leaderboard.style.highlight_max(
            subset=[c for c in leaderboard.columns
                    if c not in ("rank", "model_name", "tuned", "training_time")
                    and leaderboard[c].dtype in (float, int)]
            if problem_type != "regression" else [],
            color="#c8e6c9"
        ),
        width="stretch",
        height=380,
    )

    cached_result = st.session_state.get("best_result")
    cache_valid = (
        cached_result
        and cached_result.get("source_training_id") == id(training_result)
        and cached_result.get("best") is not None
    )
    if cache_valid:
        best = cached_result["best"]
    else:
        try:
            best = select_best_model(results, problem_type, is_binary, is_imbalanced)
        except Exception as e:
            st.error(f"Could not select best model: {e}")
            return {}

        # Holdout metrics stay unchanged, but the deployable winner should
        # learn from all valid rows after model selection.
        if problem_type in {"classification", "regression"}:
            try:
                from sklearn.base import clone
                final_model = clone(best["model"])
                final_model.fit(X, y)
                best = {**best, "model": final_model, "refit_on_full_data": True}
            except Exception as exc:
                st.warning(f"Could not refit the winner on all rows; using the split-trained model: {exc}")

    st.markdown(f"""
    <div class="winner-box">
        <div style="font-size:1.8rem"> Best Model: <strong>{best['model_name']}</strong></div>
        <div style="margin-top:8px;color:#388E3C">
    """, unsafe_allow_html=True)

    def metric_text(value) -> str:
        try:
            return f"{float(value):.4f}" if value is not None and np.isfinite(float(value)) else "N/A"
        except (TypeError, ValueError):
            return "N/A"

    if problem_type == "classification":
        st.markdown(f"Accuracy: **{metric_text(best.get('accuracy'))}** | "
                    f"F1: **{metric_text(best.get('f1'))}** | "
                    f"AUC: **{metric_text(best.get('auc'))}**")
    elif problem_type == "regression":
        st.markdown(f"R: **{metric_text(best.get('r2'))}** | "
                    f"RMSE: **{metric_text(best.get('rmse'))}** | "
                    f"MAE: **{metric_text(best.get('mae'))}**")
    else:
        st.markdown(f"Silhouette: **{metric_text(best.get('silhouette'))}** | "
                    f"Clusters: **{best.get('n_clusters','?')}**")

    if best.get("tuned"):
        st.success("This model was hyperparameter-tuned with Optuna")
    st.markdown("</div>", unsafe_allow_html=True)

    if cache_valid:
        save_info = cached_result["save_info"]
    else:
        with st.spinner("Saving best model "):
            save_info = save_best_model(
                best_result=best,
                feature_names=feature_names,
                problem_type=problem_type,
                label_map=label_map,
                target_col=training_result.get("target_col"),
                target_metadata={
                    "currency_units": problem_info.get("currency_units", []),
                    "mixed_currency": problem_info.get("mixed_currency", False),
                    "numeric_parse_rate": problem_info.get("numeric_parse_rate"),
                },
                output_dir=current_output_dir(),
            )

    if os.path.exists(save_info["metrics_path"]):
        with open(save_info["metrics_path"], "rb") as f:
            st.download_button("Download model_metrics.json", data=f.read(),
                               file_name="model_metrics.json", mime="application/json")

    if save_info.get("feature_importance") is not None:
        fi_bytes = save_info["feature_importance"].to_csv(index=False).encode()
        st.download_button("Download feature_importance.csv", data=fi_bytes,
                           file_name="feature_importance.csv", mime="text/csv")

    st.subheader("Download Trained Artifacts")
    dl_cols = st.columns(4)
    artifact_downloads = [
        ("Download best_model.pkl", save_info.get("model_path"), "best_model.pkl", "application/octet-stream"),
        ("Download feature_pipeline.pkl", os.path.join(current_output_dir(), "feature_pipeline.pkl"),
         "feature_pipeline.pkl", "application/octet-stream"),
        ("Download model_meta.json", save_info.get("meta_path"), "model_meta.json", "application/json"),
        ("Download model_metrics.json", save_info.get("metrics_path"), "model_metrics.json", "application/json"),
    ]

    for idx, (label, path, filename, mime) in enumerate(artifact_downloads):
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                with dl_cols[idx % len(dl_cols)]:
                    st.download_button(label, data=f.read(),
                                       file_name=filename, mime=mime,
                                       width="stretch")

    return {
        "best": best, "save_info": save_info, "leaderboard": leaderboard,
        "source_training_id": id(training_result),
    }


#  Phase 10: Explainability 

def run_explainability_phase(training_result: dict, best_result: dict, problem_info: dict):
    from explainability import generate_all_xai

    phase_header(10, "Model Explainability (XAI)", "")

    # FIX: check correct key "best" inside best_result dict
    if not best_result or not best_result.get("best"):
        st.warning("No best model available. Run Model Training first.")
        return

    cached_graphs = st.session_state.get("xai_graphs")
    run_xai = st.button(
        "Regenerate Explainability Plots" if cached_graphs else "Generate Explainability Plots",
        type="primary", width="stretch",
    )
    if not run_xai and not cached_graphs:
        return

    X             = training_result["X"]
    y             = training_result["y"]
    feature_names = training_result["feature_names"]
    problem_type  = problem_info["type"]
    is_binary     = problem_info.get("is_binary", True)
    label_map     = training_result.get("label_map")
    fi_df         = best_result.get("save_info", {}).get("feature_importance")

    # FIX: model lives inside best_result["best"]["model"]
    model = best_result.get("best", {}).get("model")
    if model is None:
        st.error("Model object not found in best_result. Re-run Phases 69.")
        return

    if run_xai:
        with st.spinner("Generating XAI plots (SHAP, permutation importance, etc.) "):
            try:
                xai_graphs = generate_all_xai(
                    model=model, X=X, y=y,
                    feature_names=feature_names,
                    problem_type=problem_type,
                    is_binary=is_binary,
                    label_map=label_map,
                    fi_df=fi_df,
                    output_dir=current_output_dir(),
                )
                st.session_state["xai_graphs"] = xai_graphs
            except Exception as e:
                st.error(f"XAI generation failed: {e}")
                st.code(traceback.format_exc())
                return
    else:
        xai_graphs = cached_graphs

    tabs = st.tabs(["Feature Importance", "SHAP", "Permutation",
                    "Learning Curve", "Evaluation Plots"])

    with tabs[0]:
        display_b64_image(xai_graphs.get("feature_importance"), "Feature Importance")

    with tabs[1]:
        if xai_graphs.get("shap_summary"):
            display_b64_image(xai_graphs["shap_summary"], "SHAP Summary Plot")
        else:
            st.info("SHAP not available for this model type "
                    "(install shap for full support)")

    with tabs[2]:
        display_b64_image(xai_graphs.get("permutation_importance"), "Permutation Importance")

    with tabs[3]:
        display_b64_image(xai_graphs.get("learning_curve"), "Learning Curve")

    with tabs[4]:
        if problem_type == "classification":
            c1, c2 = st.columns(2)
            with c1:
                display_b64_image(xai_graphs.get("confusion_matrix"), "Confusion Matrix")
            with c2:
                display_b64_image(xai_graphs.get("roc_curve"), "ROC Curve")
            display_b64_image(xai_graphs.get("precision_recall"), "Precision-Recall Curve")
        else:
            display_b64_image(xai_graphs.get("residuals"), "Residuals / Actual vs Predicted")



#  Phase 11: AI Model Report 

def run_model_report_phase(df, filename, training_result, best_result, fe_result,
                            problem_info, clean_result):
    from model_report import generate_html_model_report, generate_pdf_model_report

    phase_header(11, "AI Model Report Generation", "")

    run_report = st.button("Generate Model Report", type="primary", width="stretch")
    if not run_report:
        return

    problem_type  = problem_info.get("type", "unknown")

    # Resolve target column from problem_info or session state
    target_col = problem_info.get("target_col")
    if not target_col and st.session_state.target_result:
        target_col = st.session_state.target_result.get("target_col") or ""

    best          = best_result.get("best", {})
    leaderboard   = best_result.get("leaderboard", pd.DataFrame())
    save_info     = best_result.get("save_info", {})
    xai_graphs    = st.session_state.get("xai_graphs", {})
    fi_df         = save_info.get("feature_importance")
    metrics_path  = save_info.get("metrics_path", "")
    cleaning_audit= clean_result.get("audit", [])
    c_sum         = clean_result.get("clean_summary", {})

    # Build dataset_summary dict matching model_report.py expectations
    dataset_summary = {
        "filename":        filename,
        "n_rows":          df.shape[0],
        "n_cols":          df.shape[1],
        "missing_pct":     round(df.isnull().mean().mean() * 100, 2),
        "duplicate_pct":   0,
        "memory_mb":       round(df.memory_usage(deep=True).sum() / 1e6, 2),
        "numeric_cols":    df.select_dtypes(include="number").columns.tolist(),
        "categorical_cols":df.select_dtypes(include="object").columns.tolist(),
        "datetime_cols":   df.select_dtypes(include="datetime").columns.tolist(),
        "id_cols":         [],
        "constant_cols":   [],
    }

    # Build cleaning_summary dict matching model_report.py expectations
    cleaning_summary_dict = {
        "original_shape": c_sum.get("original_shape",
                                     (df.shape[0], df.shape[1])),
        "cleaned_shape":  c_sum.get("cleaned_shape",
                                     (df.shape[0], df.shape[1])),
        "rows_removed":   c_sum.get("rows_removed", 0),
        "cols_removed":   c_sum.get("cols_removed", 0),
        "total_actions":  c_sum.get("total_actions", 0),
        "missing_before": c_sum.get("missing_before", 0),
        "missing_after":  c_sum.get("missing_after", 0),
        "issues_by_type": c_sum.get("issues_by_type", {}),
    }

    with st.spinner("Generating AI model report "):
        #  HTML report 
        try:
            html_path = os.path.join(current_output_dir(), "Model_Report.html")
            generate_html_model_report(
                filename=filename,
                dataset_summary=dataset_summary,
                cleaning_summary=cleaning_summary_dict,
                cleaning_audit=cleaning_audit,
                fe_result=fe_result,
                problem_info=problem_info,
                target_col=target_col,
                leaderboard_df=leaderboard,
                best_result=best,
                xai_graphs=xai_graphs,
                fi_df=fi_df,
                model_metrics_path=metrics_path,
                output_path=html_path,
            )
            with open(html_path, "rb") as f:
                html_bytes = f.read()
            st.success("HTML report generated!")
            st.download_button("Download Model_Report.html", data=html_bytes,
                               file_name="Model_Report.html", mime="text/html",
                               width="stretch")
        except Exception as e:
            st.error(f"HTML report failed: {e}")
            st.code(traceback.format_exc())

        #  PDF report 
        try:
            pdf_path = os.path.join(current_output_dir(), "Model_Report.pdf")
            generate_pdf_model_report(
                filename=filename,
                dataset_summary=dataset_summary,
                cleaning_summary=cleaning_summary_dict,
                problem_info=problem_info,
                target_col=target_col,
                leaderboard_df=leaderboard,
                best_result=best,
                xai_graphs=xai_graphs,
                fi_df=fi_df,
                output_path=pdf_path,
            )
            if os.path.exists(pdf_path):
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                st.download_button("Download Model_Report.pdf", data=pdf_bytes,
                                   file_name="Model_Report.pdf",
                                   mime="application/pdf",
                                   width="stretch")
        except Exception as e:
            st.warning(f"PDF generation failed: {e}")


#  Phase 12: One-Click Prediction 

def run_prediction_phase():
    from predictor import load_model_artifacts, batch_predict_from_file

    phase_header(12, "One-Click Prediction", "")

    if not st.session_state.get("output_dir"):
        st.info("Upload the dataset used for training, then complete the Leaderboard phase first.")
        return

    model_path = os.path.join(current_output_dir(), "best_model.pkl")
    if not os.path.exists(model_path):
        st.warning("No trained model found. Complete Phases 6-9 first.")
        return

    try:
        artifacts = load_model_artifacts(current_output_dir())
        session_target = None
        if st.session_state.get("target_result"):
            session_target = st.session_state.target_result.get("target_col")
        artifact_target = artifacts.get("target_col") or session_target
        target_metadata = artifacts.get("target_metadata", {})
        currency_sensitive_target = bool(
            artifact_target and any(token in artifact_target.lower()
                                    for token in ("payment", "price", "amount", "salary", "revenue"))
        )
        if (artifacts.get("problem_type") == "regression" and currency_sensitive_target
                and not target_metadata.get("currency_units")):
            st.error(
                "This saved payment model has no declared target currency and was trained before "
                "currency validation was added. Its predictions are unitless and unsafe. Delete or "
                "replace the old artifacts by rerunning Phases 3-9 after converting all payments "
                "to one base currency."
            )
            return
        pipeline_meta = artifacts.get("pipeline_meta", {})
        expected_inputs = (
            pipeline_meta.get("numeric_cols", [])
            + pipeline_meta.get("cat_low_cols", [])
            + pipeline_meta.get("cat_high_cols", [])
        )
        saved_features = artifacts.get("feature_names", [])
        if artifact_target and (artifact_target in expected_inputs or artifact_target in saved_features):
            st.error(
                f"Saved model artifacts include target column `{artifact_target}` as an input feature. "
                "Re-run Phase 6-9 so the model is trained without target leakage."
            )
            return
        if session_target and not artifacts.get("target_col"):
            artifacts["target_col"] = session_target
        for warning_msg in artifacts.get("artifact_warnings", []):
            st.warning(warning_msg)
        st.info(f"Model loaded: **{artifacts.get('model_name', 'Unknown')}** | "
                f"Problem: **{artifacts.get('problem_type', '?')}**")
        if artifacts.get("saved_metrics"):
            m = artifacts["saved_metrics"]
            mc1, mc2, mc3 = st.columns(3)
            if artifacts.get("problem_type") == "classification":
                with mc1: metric_card("Accuracy", f"{m.get('accuracy', 0):.4f}")
                with mc2: metric_card("F1 Score", f"{m.get('f1', 0):.4f}")
                with mc3: metric_card("AUC",      f"{m.get('auc', 0):.4f}")
            else:
                with mc1: metric_card("R",   f"{m.get('r2', 0):.4f}")
                with mc2: metric_card("RMSE", f"{m.get('rmse', 0):.4f}")
                with mc3: metric_card("MAE",  f"{m.get('mae', 0):.4f}")
    except Exception as e:
        st.error(f"Could not load artifacts: {e}")
        return

    st.divider()
    st.subheader("Upload New Data for Prediction")
    new_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"],
                                 key="predict_upload")

    sheet_name = None
    if new_file and new_file.name.endswith((".xlsx", ".xls")):
        sheets = get_excel_sheets(new_file.read(), new_file.name)
        new_file.seek(0)
        if sheets:
            sheet_name = st.selectbox("Select sheet", sheets, key="predict_sheet")

    if new_file is None:
        st.info("Upload a file to generate predictions.")
        return

    run_pred = st.button("Generate Predictions", type="primary", width="stretch")
    if not run_pred:
        return

    with st.spinner("Running predictions "):
        try:
            file_bytes = new_file.read()
            result_df, warnings_list = batch_predict_from_file(
                file_bytes=file_bytes,
                filename=new_file.name,
                artifacts=artifacts,
                sheet_name=sheet_name,
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return

    st.success(f"Predictions generated for {len(result_df):,} rows!")

    if warnings_list:
        for w in warnings_list:
            st.warning(w)

    st.subheader("Prediction Results Preview")
    st.dataframe(result_df.head(100), width="stretch")

    if "prediction" in result_df.columns and artifacts.get("problem_type") == "classification":
        st.subheader("Prediction Distribution")
        vc = result_df["prediction"].value_counts()
        st.bar_chart(vc)

    pred_bytes, pred_filename, pred_mime = export_dataframe(result_df, "Prediction_Output")

    st.download_button(
        f"Download {pred_filename}",
        data=pred_bytes,
        file_name=pred_filename,
        mime=pred_mime,
        width="stretch",
    )


#  Main App 

def main():
    #  Session state init 
    for key in ["eda_result", "clean_result", "fe_result", "target_result",
                "training_result", "best_result", "xai_graphs", "df", "raw_df",
                "filename", "dataset_id", "output_dir"]:
        if key not in st.session_state:
            st.session_state[key] = None

    #  Sidebar 
    with st.sidebar:
        st.image(LOGO_PATH, width=72)
        st.title("AI Data Science\nAutomation Platform")
        st.caption("12-Phase End-to-End ML Pipeline")
        st.divider()

        uploaded   = st.file_uploader("Upload Dataset", type=["csv", "xlsx", "xls"])
        sheet_name = None
        if uploaded and uploaded.name.endswith((".xlsx", ".xls")):
            sheets = get_excel_sheets(uploaded.read(), uploaded.name)
            uploaded.seek(0)
            if sheets:
                sheet_name = st.selectbox("Sheet", sheets)

        theme = st.selectbox("Theme", list(config.THEMES.keys()), index=2)
        st.divider()

        st.subheader("Pipeline Phases")
        pages = {
            "Home / Upload": "home",
            "Phase 1 - EDA": "eda",
            "Phase 2 - Data Cleaning": "cleaning",
            "Phase 3 - Target & Problem": "target",
            "Phase 4-5 - Feature Engineering": "features",
            "Phase 6-7 - Train & Tune": "training",
            "Phase 8-9 - Leaderboard": "leaderboard",
            "Phase 10 - Explainability": "xai",
            "Phase 11 - AI Report": "report",
            "Phase 12 - Predict": "predict",
        }
        page        = st.radio("Navigate", list(pages.keys()), label_visibility="collapsed")
        active_page = pages[page]

        st.divider()
        st.caption("Completed = Done")
        st.caption("Phase 1 EDA: "      + ("Done" if st.session_state.eda_result      else "Pending"))
        st.caption("Phase 2 Cleaning: " + ("Done" if st.session_state.clean_result    else "Pending"))
        st.caption("Phase 3 Target: " + ("Done" if st.session_state.target_result   else "Pending"))
        st.caption("Phase 4-5 Features: " + ("Done" if st.session_state.fe_result       else "Pending"))
        st.caption("Phase 6-9 ML: "     + ("Done" if st.session_state.best_result     else "Pending"))

    apply_theme(theme)

    #  Load dataset 
    if uploaded is not None:
        file_bytes = uploaded.read()
        incoming_id = dataset_fingerprint(file_bytes, uploaded.name, sheet_name)
        try:
            loaded_df = load_data(file_bytes, uploaded.name, sheet_name)
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(f"Could not read `{uploaded.name}`: {exc}")
            st.info("Save the file as CSV UTF-8 or upload the original Excel workbook, then try again.")
            st.stop()
        except Exception as exc:
            st.error(f"Could not read `{uploaded.name}`: {exc}")
            st.stop()
        if incoming_id != st.session_state.dataset_id:
            reset_pipeline_state("dataset")
            st.session_state.dataset_id = incoming_id
            st.session_state.output_dir = os.path.join(config.OUTPUT_DIR, incoming_id[:12])
            st.session_state.raw_df = loaded_df
            st.session_state.df = loaded_df.copy()
        elif st.session_state.raw_df is None:
            st.session_state.raw_df = loaded_df
        df = (st.session_state.clean_result.get("cleaned_df")
              if st.session_state.clean_result else st.session_state.raw_df)
        st.session_state.filename = uploaded.name
    else:
        df       = st.session_state.df
        filename = st.session_state.filename or "dataset"

    if uploaded:
        filename = uploaded.name

    #  HOME 
    if active_page == "home":
        st.title("AI Data Science Automation Platform")
        st.caption("Upload a dataset and run the complete 12-phase ML pipeline automatically.")

        if df is None:
            st.info("Upload a CSV or Excel file from the sidebar to get started.")
            st.markdown("""
            ### 12-Phase Automation Pipeline
            | Phase | Name | Description |
            |---|---|---|
            | 1 | **EDA** | Auto profiling, stats, charts, insights |
            | 2 | **Data Cleaning** | Fix 12 categories of data quality issues |
            | 3 | **Target Detection** | Auto-detect target + problem type |
            | 4-5 | **Feature Engineering** | Encoding, scaling, log transforms, datetime |
            | 6-7 | **Model Training** | Train 12+ models + Optuna tuning |
            | 8-9 | **Leaderboard** | Compare & select best model |
            | 10 | **Explainability** | SHAP, permutation, confusion matrix |
            | 11 | **AI Report** | Professional PDF + HTML report |
            | 12 | **Predict** | One-click prediction on new data |
            """)
        else:
            st.success(f"Dataset loaded: **{filename}** - "
                       f"{df.shape[0]:,} rows x {df.shape[1]} columns")
            st.subheader("Dataset Preview")
            st.dataframe(df.head(50), width="stretch")
            c1, c2, c3, c4 = st.columns(4)
            with c1: metric_card("Rows",    f"{df.shape[0]:,}")
            with c2: metric_card("Columns", str(df.shape[1]))
            with c3: metric_card("Memory",  f"{memory_usage_mb(df):.1f} MB")
            with c4: metric_card("Missing", f"{df.isnull().mean().mean()*100:.1f}%")
            st.info("Use the sidebar to navigate through the 12 phases.")

    #  EDA 
    elif active_page == "eda":
        st.title("Phase 1 - Automatic EDA")
        if df is None:
            st.warning("Please upload a dataset first.")
            return

        run_btn = st.button("Generate Full EDA", type="primary", width="stretch")
        if st.session_state.eda_result:
            st.success("EDA already completed. Showing results (re-run to refresh).")
            show_eda_results(st.session_state.eda_result, df)

        if run_btn:
            os.makedirs(current_output_dir(), exist_ok=True)
            progress = st.progress(0, text="Initialising ")
            log_area = st.empty()
            logger   = EDALogger(os.path.join(current_output_dir(), "EDA_Log.txt"))
            logger.info(f"EDA started  {filename}")
            try:
                result = run_eda(st.session_state.raw_df, filename, logger, progress, log_area)
                st.session_state.eda_result = result
                st.rerun()
            except Exception as e:
                st.error(f"EDA failed: {e}")
                st.code(traceback.format_exc())
            finally:
                logger.close()

    #  CLEANING 
    elif active_page == "cleaning":
        st.title("Phase 2 - Intelligent Data Cleaning")
        if df is None:
            st.warning("Please upload a dataset first.")
            return

        if st.session_state.eda_result and st.session_state.eda_result.get("clean_bytes"):
            st.info("Phase 2 starts from the original upload; the EDA quick-clean export is separate.")

        result = run_cleaning_phase(st.session_state.raw_df)
        if result:
            reset_pipeline_state("cleaning")
            st.session_state.clean_result = result
            st.session_state.df           = result["cleaned_df"]

    #  FEATURES 
    elif active_page == "features":
        st.title("Phase 4-5 - Automatic Feature Engineering")
        # FIX: safe None-check instead of truth-value on DataFrame
        working_df = (st.session_state.clean_result.get("cleaned_df")
                      if st.session_state.clean_result is not None else None)
        if working_df is None:
            working_df = df
        if working_df is None:
            st.warning("Please upload a dataset first.")
            return

        if not st.session_state.target_result:
            st.warning("Please complete Phase 3 (Target & Problem) before Feature Engineering.")
            return

        target_col = None
        if st.session_state.target_result:
            target_col = st.session_state.target_result.get("target_col")

        result = run_feature_engineering_phase(working_df, target_col)
        if result:
            reset_pipeline_state("features")
            st.session_state.fe_result = result

    #  TARGET 
    elif active_page == "target":
        st.title("Phase 3 - Target Detection & Problem Type")
        working_df = (st.session_state.clean_result.get("cleaned_df")
                      if st.session_state.clean_result is not None else None)
        if working_df is None:
            working_df = df
        if working_df is None:
            st.warning("Please upload a dataset first.")
            return

        result = run_target_detection_phase(working_df)
        if result:
            previous_target = (st.session_state.target_result or {}).get("target_col")
            previous_type = ((st.session_state.target_result or {}).get("problem_info") or {}).get("type")
            new_type = (result.get("problem_info") or {}).get("type")
            if result.get("target_col") != previous_target or new_type != previous_type:
                reset_pipeline_state("target")
            st.session_state.target_result = result

    #  TRAINING 
    elif active_page == "training":
        st.title("Phase 6-7 - Train Multiple Models + Tuning")
        working_df = (st.session_state.clean_result.get("cleaned_df")
                      if st.session_state.clean_result is not None else None)
        if working_df is None:
            working_df = df
        if working_df is None:
            st.warning("Please upload a dataset first.")
            return
        if not st.session_state.target_result:
            st.warning("Please complete Phase 3 (Target Detection) first.")
            return
        if not st.session_state.fe_result:
            st.warning("Please complete Phase 4-5 (Feature Engineering) first.")
            return

        target_col   = st.session_state.target_result.get("target_col")
        problem_info = st.session_state.target_result.get("problem_info", {})
        fe_result    = st.session_state.fe_result

        result = run_model_training_phase(working_df, target_col, problem_info, fe_result)
        if result:
            reset_pipeline_state("training")
            st.session_state.training_result = result

    #  LEADERBOARD 
    elif active_page == "leaderboard":
        st.title("Phase 8-9 - Leaderboard & Best Model")
        if not st.session_state.training_result:
            st.warning("Please complete Phase 6-7 (Model Training) first.")
            return

        problem_info = st.session_state.target_result.get("problem_info", {})
        result = run_leaderboard_phase(st.session_state.training_result, problem_info)
        if result:
            st.session_state.best_result = result

    #  XAI 
    elif active_page == "xai":
        st.title("Phase 10 - Model Explainability")
        if not st.session_state.training_result or not st.session_state.best_result:
            st.warning("Please complete Phases 6-9 first.")
            return

        problem_info = st.session_state.target_result.get("problem_info", {})
        run_explainability_phase(
            st.session_state.training_result,
            st.session_state.best_result,
            problem_info,
        )

    #  REPORT 
    elif active_page == "report":
        st.title("Phase 11 - AI Model Report")
        if not st.session_state.best_result:
            st.warning("Please complete Phases 6-9 first to have a trained model.")
            return

        # FIX: safe None-check  avoids "truth value of DataFrame is ambiguous"
        working_df = (st.session_state.clean_result.get("cleaned_df")
                      if st.session_state.clean_result is not None else None)
        if working_df is None:
            working_df = df

        problem_info = (st.session_state.target_result.get("problem_info", {})
                        if st.session_state.target_result else {})

        run_model_report_phase(
            df=working_df,
            filename=filename if uploaded else (st.session_state.filename or "dataset"),
            training_result=st.session_state.training_result,
            best_result=st.session_state.best_result,
            fe_result=st.session_state.fe_result or {},
            problem_info=problem_info,
            clean_result=st.session_state.clean_result or {},
        )

    #  PREDICT 
    elif active_page == "predict":
        st.title("Phase 12 - One-Click Prediction")
        run_prediction_phase()


if __name__ == "__main__":
    main()


