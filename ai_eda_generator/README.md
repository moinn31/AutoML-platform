# 🤖 AI Data Science Automation Platform

> Upload any CSV/Excel → Run the complete 12-phase ML pipeline automatically.

---

## 🚀 Quick Start

```bash
cd ai_eda_generator

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

streamlit run streamlit_app.py
```

App opens at **http://localhost:8501**

---

## 📋 12-Phase Pipeline

| Phase | Name | What it does |
|---|---|---|
| 1 | **Automatic EDA** | Dataset profiling, missing values, correlations, outliers, statistical tests, visualisations, Jupyter Notebook, HTML/PDF report |
| 2 | **Intelligent Data Cleaning** | Fixes 12 issue types: null strings, whitespace, duplicates, constants, wrong dtypes, mixed dtypes, date formatting, infinite values, missing values, outliers, rare categories |
| 3 | **Feature Engineering** | Encoding (OHE, ordinal, binary), scaling, log transforms, datetime features, low-variance removal |
| 4-5 | **Target Detection & Problem Type** | AI suggests target column, detects Classification / Regression / Clustering / Time Series |
| 6 | **Train Multiple Models** | 12 classifiers or 13 regressors or 4 clustering algorithms in parallel |
| 7 | **Hyperparameter Tuning** | Optuna Bayesian optimisation on top-N models |
| 8-9 | **Leaderboard & Best Model** | Ranked comparison table, auto-selects best model, saves `best_model.pkl` + `model_metrics.json` + `feature_importance.csv` |
| 10 | **Explainability (XAI)** | Feature importance, SHAP, permutation importance, learning curve, confusion matrix, ROC, PR curve, residual plots |
| 11 | **AI Model Report** | Professional `Model_Report.html` + `Model_Report.pdf` with full pipeline summary |
| 12 | **One-Click Prediction** | Upload `New_Data.xlsx` → auto-load `best_model.pkl` → download `Prediction_Output.xlsx` |

---

## 📁 Folder Structure

```
ai_eda_generator/
├── streamlit_app.py          ← Main app (all 12 phases)
├── analysis.py               ← EDA computation engine
├── visualization.py          ← Chart generation
├── insights.py               ← Markdown commentary
├── notebook_generator.py     ← Jupyter Notebook builder
├── report_generator.py       ← HTML + PDF EDA report
├── cleaning.py               ← Phase 2: data cleaning
├── feature_engineering.py    ← Phase 3: feature pipeline
├── target_detection.py       ← Phase 4-5: target + problem type
├── model_training.py         ← Phase 6-7: training + Optuna tuning
├── model_selection.py        ← Phase 8-9: leaderboard + best model
├── explainability.py         ← Phase 10: SHAP + XAI plots
├── model_report.py           ← Phase 11: AI model report
├── predictor.py              ← Phase 12: batch prediction
├── config.py                 ← Central configuration
├── requirements.txt
└── utils/
    ├── logger.py
    └── helpers.py
```

---

## 🔧 Configuration (`config.py`)

```python
HIGH_CARDINALITY_THRESHOLD = 50
CORRELATION_HIGH_THRESHOLD = 0.85
OUTLIER_ZSCORE_THRESHOLD   = 3.0
MISSING_CRITICAL_THRESHOLD = 0.50
VIF_HIGH_THRESHOLD         = 10.0
SAMPLE_SIZE                = 50_000   # rows for large-dataset sampling
```

---

## 📦 Key Dependencies

- **streamlit** — UI
- **scikit-learn** — models, pipelines, metrics
- **xgboost, lightgbm, catboost** — gradient boosting
- **optuna** — Bayesian hyperparameter tuning
- **shap** — model explainability
- **reportlab** — PDF generation
- **joblib** — model serialisation
