# Reproducible ML Experimentation and Model Selection System

A config-driven ML experimentation pipeline for the **Telco Customer Churn**
dataset. Trains, evaluates, and compares models with multi-seed validation,
threshold analysis, and full MLflow tracking -- emphasizing reproducibility
and informed decision-making over raw metric optimization.

![Architecture](docs/architecture.png)

## Key Capabilities

- **Deterministic splits** with fixed seeds and stratified sampling
- **Multi-seed evaluation** with per-model summary statistics (mean/std/min/max)
- **Class-imbalance-aware training** (`class_weight="balanced"`, `scale_pos_weight`)
- **Pluggable feature engineering** with raw vs. engineered comparison
- **Multi-model support**: Logistic Regression, Random Forest, XGBoost
- **Precision-recall curves** and **threshold sweep analysis** for operating-point selection
- **Full MLflow integration**: params, metrics, artifacts, PR curves, model registry

## Project Layout

```
mlflow-experimentation-platform/
├── configs/                  # YAML experiment configs
│   ├── default.yaml          # Engineered features, 5 seeds, balanced weights
│   └── raw_features.yaml     # Raw features baseline (no engineering)
├── data/                     # Dataset (downloaded locally)
├── docs/
│   ├── analysis_report.md    # Full analysis report with findings
│   └── architecture.png      # System architecture diagram
├── scripts/
│   └── download_data.py      # Dataset download helper
├── src/mlflow_experimentation/
│   ├── config.py             # Pydantic v2 settings (YAML + env overrides)
│   ├── data/                 # Loader, schema validation, type coercion
│   ├── features/             # Pluggable feature engineering
│   ├── models/               # Model factory (LR, RF, XGBoost)
│   ├── training/             # sklearn Pipeline + stratified splitting
│   ├── evaluation/           # Metrics, confusion matrix, feature importance
│   ├── tracking/             # MLflow client, model registry
│   └── run.py                # Main pipeline orchestrator
├── tests/                    # Unit and smoke tests
├── .github/workflows/ci.yml  # GitHub Actions CI
├── Dockerfile                # Containerized execution
├── pyproject.toml            # Build config and dependencies
└── requirements.txt          # Pinned dependencies
```

## Quickstart

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 3. Download dataset

```bash
python scripts/download_data.py --output data/Telco-Customer-Churn.csv
```

### 4. (Optional) Start MLflow UI

This keeps running -- leave the terminal open.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```

### 5. Run training (new terminal, same venv)

```bash
# Engineered features (default)
python -m mlflow_experimentation --config configs/default.yaml

# Raw features baseline
python -m mlflow_experimentation --config configs/raw_features.yaml
```

### 6. Run tests

```bash
pytest -v
```

## Configuration

All settings live in YAML files under `configs/`. Environment variables
override file values using the prefix `MLFLOW_` and nested delimiter `__`:

```bash
# Example overrides
set MLFLOW_PROJECT__EXPERIMENT_NAME=telco-churn-v2
set MLFLOW_PROJECT__TRACKING_URI=sqlite:///mlflow.db
```

## Results Summary

Multi-seed evaluation (5 seeds) with class-imbalance handling:

| Model | F1 (mean ± std) | Recall (mean ± std) |
|---|---|---|
| **Logistic Regression** | **0.6264 ± 0.0073** | **0.7941 ± 0.0159** |
| Random Forest | 0.6263 ± 0.0184 | 0.6930 ± 0.0230 |
| XGBoost | 0.6180 ± 0.0136 | 0.7032 ± 0.0202 |

**Key finding:** Class-imbalance handling was the dominant factor (+5 F1, +26 recall).
Logistic Regression wins on recall, stability, and interpretability.

See [docs/analysis_report.md](docs/analysis_report.md) for the full analysis.

## Docker

```bash
docker build -t ml-experimentation .
docker run -v $(pwd)/data:/app/data -v $(pwd)/mlruns:/app/mlruns ml-experimentation
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| ML Framework | scikit-learn, XGBoost |
| Experiment Tracking | MLflow (SQLite backend) |
| Configuration | Pydantic v2 + YAML |
| Preprocessing | sklearn Pipeline (StandardScaler, OneHotEncoder) |
| CI | GitHub Actions |
| Container | Docker |

## License

MIT
