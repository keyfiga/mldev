  # Heart Disease Prediction (`heart_disease_XGBoost.ipynb`)

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%26%20GridSearchCV-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-XGBRegressor-green.svg)](https://xgboost.readthedocs.io/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1O-lV8lDLW1q9tnCZAwWGbwA1FTQsHDFe)

A Google Colab notebook for preprocessing `heart_disease_combined.csv` and tuning an XGBoost regression model with `scikit-learn` pipelines and 5-fold cross-validation.

## Repository Structure

```text
.
├── heart_disease_XGBoost.ipynb              # Main Colab notebook
├── heart_disease_combined.csv   # Input dataset (not tracked if gitignored/local)
└── README.md

# Heart Disease Prediction (`heart_disease_XGBoost.ipynb`)

A Google Colab workflow for loading, cleaning, preprocessing, and tuning an XGBoost regression model on the `heart_disease_combined.csv` dataset.

## Overview

The notebook follows a standard tabular ML workflow:

1. **Data Loading & Inspection:** Reads `heart_disease_combined.csv` with `pandas` and inspects the schema with `.head(n=10)` and `.info()`.
2. **Missing-Value Filtering:** Drops columns with more than 50% missing values (`dropna(thresh=len(heart_disease) * 0.5, axis=1)`).
3. **Train / Validation Split:** Splits `heart_disease` into features `X` (dropping `target`) and target `y` (`test_size=0.2`, `random_state=0`).
4. **Preprocessing Pipeline (`ColumnTransformer`):**
   - **Numerical columns** (`int64`, `float64`): `SimpleImputer(strategy='mean')`
   - **Categorical columns** (remaining columns): `Pipeline` with `SimpleImputer(strategy='most_frequent')` and `OneHotEncoder(handle_unknown='ignore')`
5. **Model & Hyperparameter Tuning:** Wraps the preprocessor and `XGBRegressor` in a `Pipeline`, then runs 5-fold `GridSearchCV` using `scoring='neg_mean_absolute_error'` over:
   - `XGmodel__random_state`: `[0, 1]`
   - `XGmodel__n_estimators`: `[100, 250, 500, 750, 1000]`
   - `XGmodel__learning_rate`: `[0.025, 0.05, 0.075, 0.01]`
6. **Results Inspection:** Converts `mod.cv_results_` into `gridResults` to compare split scores, means, and ranks.

## Requirements

- `pandas`
- `scikit-learn`
- `xgboost`

## Notes & Caveats / Future Improvements

- **Target / Task Type:** `target` is treated as a continuous regression problem via `XGBRegressor` and MAE (`neg_mean_absolute_error`). `target` is binary or multi-class, consider `XGBClassifier` and classification metrics.
- **GridSearchCV Caveats:** `learning_rate` includes `0.01` alongside `0.025`, `0.05`, and `0.075`, and `random_state` is in the grid even though the top-ranked rows in the visible output show identical scores across `0` and `1`.
- **Dataset Path:** Ensure `heart_disease_combined.csv` is available in the Colab working directory before running the first cell.
