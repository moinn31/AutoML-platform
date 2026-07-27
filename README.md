# AutoML Platform

An automated data-science and machine-learning platform built with Python and
Streamlit. Upload a CSV or Excel workbook to run exploratory data analysis,
cleaning, feature engineering, target detection, model comparison,
hyperparameter tuning, explainability, report generation, and batch prediction.

## Features

- Automatic EDA with statistical analysis and visualizations
- Intelligent data cleaning with an auditable change log
- Target-column and ML problem-type detection
- Reusable feature-engineering pipelines
- Classification, regression, and clustering model comparison
- Optuna hyperparameter tuning
- SHAP and permutation-based model explainability
- HTML, PDF, Excel, and Jupyter Notebook exports
- Saved-model prediction on new CSV or Excel data

## Run locally

```bash
cd ai_eda_generator
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
..\.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
source ../.venv/bin/activate
```

Install dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open <http://localhost:8501>.

## Project structure

```text
ai_eda_generator/
├── ai_eda_generator/
│   ├── streamlit_app.py
│   ├── analysis.py
│   ├── cleaning.py
│   ├── feature_engineering.py
│   ├── target_detection.py
│   ├── model_training.py
│   ├── model_selection.py
│   ├── explainability.py
│   ├── predictor.py
│   └── requirements.txt
└── tests/
    └── test_core_pipeline.py
```

Generated reports, plots, trained models, local virtual environments, and
CatBoost training logs are excluded from version control.
