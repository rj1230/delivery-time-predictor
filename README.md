<div align="center">

# Food Delivery Time Prediction

### An end-to-end machine learning pipeline that predicts delivery time to within 3.9 minutes

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tuned_Regressor-189AB4)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Educational_%26_Portfolio-yellow.svg)](#license)

<!-- Live demo: add your Streamlit app link here, e.g. **[Try the live demo](https://your-app.streamlit.app)** -->

</div>

---

## Summary

Accurate delivery estimates improve customer trust, rider planning and operations. This project turns raw order records into a minute-level delivery-time prediction, covering the full workflow: data cleaning, exploratory analysis, feature engineering, model comparison, tuning, evaluation and deployment as a single portable artifact.

On 45,593 real-world orders, the final tuned XGBoost model explains **83% of the variation in delivery time** and predicts it to within **3.9 minutes (RMSE)** on unseen orders. That is a **37% reduction in error** compared with a linear baseline, on deliveries that average 26 minutes.

## At a Glance

| | |
|---|---|
| **Problem** | Supervised regression: predict delivery time in minutes |
| **Data** | 45,593 orders with rider, route, traffic, weather and timing details |
| **Final model** | Tuned XGBoost |
| **Test R²** | 0.83 |
| **Test RMSE** | 3.9 min (linear baseline: 6.2 min) |
| **Deliverables** | Reproducible pipeline, saved `.joblib` model, CLI, Streamlit app |

---

## Approach

```mermaid
flowchart LR
    A["Raw orders<br/>45,593 rows"] --> B["Stateless cleaning<br/>+ feature engineering"]
    B --> C["Train / test split<br/>80 / 20"]
    C --> D["Pipeline: impute, encode,<br/>scale, regressor"]
    D --> E["Cross-validate<br/>4 candidate models"]
    E --> F["Tune XGBoost<br/>RandomizedSearchCV"]
    F --> G["Select by CV MAE"]
    G --> H["Evaluate on<br/>held-out test set"]
    H --> I["Save single<br/>.joblib artifact"]
    I --> J["CLI + Streamlit UI"]
```

1. **Clean:** parse malformed text fields (such as `conditions Sunny` and `(min) 24`), convert `"NaN"` strings to true nulls, and handle invalid ratings.
2. **Engineer features:** Haversine distance between restaurant and drop-off, plus order hour and day of week.
3. **Compare models:** linear regression, decision tree, random forest and XGBoost, cross-validated on identical folds.
4. **Tune and select:** randomized hyperparameter search for XGBoost, with the final model chosen by cross-validated MAE.
5. **Evaluate and ship:** scores on a held-out 20% test set, then one `.joblib` artifact that bundles preprocessing and model.

---

## Results

| Model | Train R² | Test R² | Test RMSE (min) | Generalization |
|---|---:|---:|---:|---|
| Linear (baseline) | 0.58 | 0.57 | 6.2 | Underfits |
| Decision Tree | 1.00 | 0.67 | 5.5 | Heavily overfits |
| Random Forest | 0.97 | 0.82 | 4.0 | Overfits |
| **Tuned XGBoost** | **0.85** | **0.83** | **3.9** | **Best balance** |

**What the results show**
- Tuned XGBoost has both the lowest error and the smallest gap between train and test scores (0.85 vs 0.83), so it generalizes best.
- Hyperparameter tuning cut the XGBoost test RMSE from 4.0 to 3.9 minutes.
- A typical prediction is off by about 3.9 minutes, against a spread (standard deviation) of 9.4 minutes in actual delivery times.
- A meal-period feature (lunch and dinner rushes) was tested and dropped: it did not improve adjusted R².

## Key Data Insights

- **Festival days run 76% longer:** 45.5 vs 25.9 minutes on average.
- **Traffic matters a lot:** jammed roads add about 45% over low traffic (31.2 vs 21.5 minutes).
- **Distance and time of day** are engineered from raw coordinates and timestamps, turning four GPS columns and a text timestamp into model-ready signals.

---

## Engineering Practices

- **Leakage-safe by design:** cleaning is stateless, and all fitted preprocessing (imputation, encoding, scaling) lives inside one scikit-learn `Pipeline`, so no statistic is learned from data the model should not see.
- **Reproducible:** identical cross-validation folds, fixed random seeds and a single saved artifact, so training and inference use exactly the same preprocessing.
- **Robust data handling:**
  - Ratings outside 0 to 5 are treated as invalid and imputed.
  - Distances of 100 km or more (about 1% of records, all corrupt GPS coordinates) are removed.
  - Numeric gaps use the median and categorical gaps use the most frequent value.
  - Unknown categories at inference time are handled safely by the encoder.
- **Beyond a single score:** MAE, RMSE and R², plus error broken down by traffic density and city type.

## Skills Demonstrated

- End-to-end ML workflow, from raw data to a deployable model
- Cleaning messy, real-world data and engineering features from coordinates and timestamps
- Model comparison, hyperparameter tuning and diagnosing overfitting versus underfitting
- Leakage-safe pipelines and reproducible experimentation
- Packaging a model for use through a CLI and a Streamlit interface

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Data and analysis | pandas, NumPy, Matplotlib, Seaborn |
| Modeling | scikit-learn (Pipeline, cross-validation), XGBoost |
| Deployment | joblib, Streamlit, command-line interface |

---

<!-- Paste your existing "Project Structure" and "Quick Start" sections here. -->

## Limitations and Next Steps

- **Validation:** the main evaluation uses a random split. A time-based split would better reflect real forecasting conditions.
- **Rare events:** festival days are only about 2% of orders (896 rows), so predictions on those days are less well supported.
- **Inputs:** the model uses recorded conditions rather than live traffic or weather feeds.
- **Next steps:** prediction intervals instead of single-point estimates, drift monitoring, and serving the model through an API.

## License

Available for educational and portfolio use.

<!-- Add an "Author" section here with your name, LinkedIn, GitHub and email so recruiters can reach you. -->
