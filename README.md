<div align="center">

# Food Delivery Time Prediction

### An end-to-end, MLflow-tracked regression pipeline for predicting delivery times on future orders

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tuned_Regressor-189AB4)](https://xgboost.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-3.x_Tracking_%26_Registry-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Educational_%26_Portfolio-lightgrey.svg)](#license)

</div>

---

## Overview

Accurate delivery-time estimation directly impacts customer retention, dispatch efficiency, and rider allocation. This repository implements a reproducible, leakage-safe regression pipeline that transforms raw order logs into minute-level delivery forecasts—complete with chronological validation, slice-level error analysis, MLflow experiment tracking, and portable model packaging.

Evaluated on **45,593** real-world orders (**45,162** valid after removing 431 rows with missing targets or corrupt GPS coordinates), the selected **XGBoost** model explains **82.6%** of delivery-time variance (**R² = 0.826**) and achieves **3.121 min MAE** (**3.880 min RMSE**) on unseen future orders after `2022-03-29`—a **36.2% reduction in cross-validated MAE** (`4.856 → 3.099 min`) relative to the linear baseline.

| Attribute | Specification |
|---|---|
| **Task** | Supervised regression — delivery duration (minutes) |
| **Dataset** | 45,593 orders (45,162 valid after coordinate & target filtering) |
| **Validation Strategy** | Chronological 80/20 split (36,741 train / 8,421 future test) + 3-fold CV |
| **Selected Model** | Tuned `XGBRegressor` (`RandomizedSearchCV`, 25 candidates × 3 folds) |
| **Test Performance** | **MAE:** 3.121 min · **RMSE:** 3.880 min · **R²:** 0.826 |
| **Experiment Tracking** | MLflow (SQLite backend, nested CV runs, schema signatures, registry `v1`) |
| **Artifacts** | MLflow logged model (`skops`-verified) + local `.joblib` pipeline, CLI, Streamlit UI |

---

## Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>45,593 orders"] --> B["Stateless cleaning<br/>& feature engineering"]
    B --> C["Chronological split<br/>36,741 train / 8,421 test"]
    C --> D["scikit-learn Pipeline<br/>impute · encode · scale"]
    D --> E["3-fold CV<br/>baseline comparison"]
    E --> F["RandomizedSearchCV<br/>XGBoost tuning"]
    F --> G["Model selection<br/>by CV MAE"]
    G --> H["Single evaluation on<br/>future test split"]
    H --> I["MLflow Registry (v1)<br/>+ .joblib artifact"]
    I --> J["CLI & Streamlit UI"]
```

### Pipeline Stages
1. **Stateless Preprocessing (`prepare_features`):** Parses malformed strings (`conditions Sunny`, `(min) 24`), normalizes missing-value tokens to `NaN`, removes records with missing targets or implausible distances (≥100 km), and treats ratings outside `[0, 5]` as missing. Because no statistics are fitted here, the exact same logic runs safely before splitting and during inference.
2. **Feature Engineering:** Computes great-circle **Haversine distance** from raw restaurant and delivery coordinates, extracts `order_hour` and `order_dow` (`dt.day_of_week`), and casts numeric columns to `float64` to guarantee MLflow schema compatibility when missing values appear at inference.
3. **Encapsulated Transformation:** All stateful steps (`SimpleImputer`, `OrdinalEncoder`, `OneHotEncoder`, `StandardScaler`) reside inside a single `scikit-learn` `ColumnTransformer` + `Pipeline`, preventing data leakage and feature-column drift.
4. **Model Selection & Tuning:** Benchmarks Linear Regression, Random Forest, and default XGBoost on identical 3-fold CV splits, then tunes XGBoost via `RandomizedSearchCV` (`25` candidates × `3` folds, multithreaded within XGBoost to keep Windows memory usage bounded).
5. **Tracking & Packaging:** Logs parameters, CV/test metrics, EDA figures, and input/output signatures to MLflow using nested child runs and `skops_trusted_types`, then exports a standalone `.joblib` bundle for local inference.

---

## Evaluation Results

### Cross-Validation Comparison (Train Split — 36,741 rows, 3-fold CV)

| Model | CV MAE (min) | CV RMSE (min) | CV R² | Assessment |
|---|---:|---:|---:|---|
| Linear Regression | 4.856 | 6.078 | 0.582 | Underfits non-linear interactions |
| Random Forest | 3.177 | 4.011 | 0.818 | Strong baseline improvement (-1.68 min MAE) |
| XGBoost (default) | 3.137 | 3.945 | 0.824 | Faster and more accurate than Random Forest |
| **XGBoost (tuned)** | **3.099** | **3.896** | **0.828** | **Selected model** |

### Held-Out Test Performance (Orders after `2022-03-29` — 8,421 rows)

| Metric | Value |
|---|---:|
| **MAE** | **3.121 min** |
| **RMSE** | **3.880 min** |
| **R²** | **0.826** |

> **Best tuned hyperparameters:** `n_estimators=300`, `max_depth=8`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=1.0`, `min_child_weight=5`, `reg_alpha=1`, `reg_lambda=1`.

### Slice-Level Error Analysis (Test Set MAE)

| Traffic Density | MAE (min) | Orders | | City Type | MAE (min) | Orders |
|---|---:|---:|---|---|---:|---:|
| Low | 2.68 | 2,847 | | Semi-Urban | 2.64 | 34 |
| Medium | 3.01 | 2,049 | | Urban | 3.05 | 1,818 |
| High | 3.41 | 869 | | Metropolitian | 3.15 | 6,343 |
| Jam | 3.50 | 2,569 | | | | |

**Key Findings**
- **Temporal generalization:** CV MAE (`3.099 min`) and future-order Test MAE (`3.121 min`) align within `0.02 min`, indicating minimal overfitting.
- **Controlled tail error:** Test RMSE (`3.880 min`) remains close to MAE (`3.121 min`), suggesting few extreme outlier predictions.
- **Congestion sensitivity:** Error increases monotonically with congestion (`2.68 min` in Low traffic vs. `3.50 min` in Jam conditions), reflecting higher real-world variance during peak delays.

---

## Engineering Highlights

- **Leakage Prevention:** Clean separation between stateless row-level transforms and pipeline-fitted transformers guarantees identical behavior across training, CV, and inference.
- **MLflow 3.x Governance:**
  - Persistent SQLite tracking backend (`sqlite:///mlflow.db`) with parent/nested child runs per model family.
  - Enforced input/output signatures with `float64` numeric casting to eliminate NaN-related schema errors.
  - Explicit `skops_trusted_types` allowlist (`numpy.dtype`, `xgboost.core.Booster`, `xgboost.sklearn.XGBRegressor`) for safe serialization.
  - Registered production candidate in the MLflow Model Registry (`v1`).
- **Defensive Data Handling:** Drops implausible GPS records (≥100 km) during training, imputes missing/out-of-range values gracefully, and handles unseen inference categories via `OneHotEncoder(handle_unknown="ignore")` and `OrdinalEncoder(handle_unknown="use_encoded_value")`.

---

## Quick Start

```powershell
# 1. Train, generate EDA figures, and log runs/models to MLflow
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python ml_1.py train --data "Food delivery.csv" --eda

# 2. Launch the MLflow Tracking UI
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 3. Run batch inference on new raw order data
python ml_1.py predict --input new_orders.csv --output predictions.csv
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.10+ |
| **Data & Visualization** | pandas, NumPy, Matplotlib |
| **Modeling & Validation** | scikit-learn (`Pipeline`, `ColumnTransformer`, `RandomizedSearchCV`), XGBoost |
| **MLOps & Tracking** | MLflow (SQLite backend, Model Registry, `skops`) |
| **Serving & Packaging** | `joblib`, CLI, Streamlit |

---

## Limitations & Future Work

- **Sparse slices:** `Semi-Urban` orders comprise only 34 test records, and festival days represent ~2% of the dataset, leading to higher metric variance on those segments.
- **Static inputs:** Features rely on recorded order-time conditions rather than live traffic, routing, or weather APIs.
- **Roadmap:** Add quantile/prediction intervals for uncertainty-aware ETAs, implement automated data-drift monitoring, and expose the registered MLflow model behind a FastAPI service.

## License

Released for educational and portfolio use.
