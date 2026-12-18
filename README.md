# California Housing Price Prediction

## Overview

This project attempts to estimate the closing sale price of California single-family homes using property characteristics such as living area, lot size, bedrooms, bathrooms, and year built, along with location and school district features.

## Dataset Source

We utilized data from California Regional MLS listing and sold records from February 2025 through April 2026. The raw MLS data is not included in this public repository. 

## Preprocessing

- Removed exact duplicates and excluded records with unresolved listing-key or closing-price conflicts. We also reviewed unusual lot sizes and filtered invalid values and missing required fields.
- Converted yes/no fields to binary values. Filled missing garage spaces, parking spaces that remained missing after cleaning, and annual association fees with training-set medians, using flags to distinguish imputed values from recorded values.
- Calculated living area per bedroom and matched property coordinates to school district boundaries.
- Target-encoded city, ZIP code, and school district. Training rows were encoded out of fold, and validation and test rows used encoders fitted on training data.

## Models Tested and Best Results

We compared **linear regression, decision tree, random forest, XGBoost, and LightGBM** machine learning models. We selected an **84% LightGBM / 16% XGBoost** blend using validation metric results, favoring median absolute percentage error (MdAPE). The final models were refitted with the validation sets included and evaluated on the separate April 2026 test holdout. 

Shown below are the test metric results of our models before reintroducing the validation sets

| Model | Test R² | MdAPE | MAPE | MedAE ($) | MAE ($) | RMSE ($) |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | 0.7044 | 19.46% | 28.22% | 190,224.57 | 322,149.22 | 753,238.54 |
| Decision Tree | 0.5475 | 11.70% | 18.10% | 105,000.00 | 278,855.45 | 932,015.59 |
| Random Forest | 0.8101 | 8.10% | 12.83% | 72,849.86 | 194,376.88 | 603,685.50 |
| XGBoost | 0.8069 | 8.00% | 12.39% | 72,578.56 | 186,786.94 | 608,751.12 |
| LightGBM | 0.8102 | 7.59% | 11.85% | 68,261.95 | 184,148.71 | 603,669.15 |
| LightGBM/XGBoost blend | 0.8142 | 7.59% | 11.80% | 68,524.49 | 182,515.52 | 597,167.61 |


Shown below are the test metric results of 84/16 LightGBM/XGBoost model after reintroducing the validation sets to our training data.

| Metric | Final 84/16 blend |
|---|---:|
| R² |**0.8122** |
| MdAPE | **7.57%** |
| MAPE | **11.71%** |
| Median absolute error | **$68,221.94** |
| MAE | **$181,738.78** |
| RMSE | **$600,413.96** |

The results cover **10,080 eligible holdout sales after preprocessing**. The blend performed best on homes selling for $500K–$1M (5.72% MdAPE) but was less reliable for luxury homes. See [metrics_summary.csv](metrics_summary.csv) for more results and evaluation metrics.

## Reproduce Training and Evaluation

1. **Company access required:** Obtain the monthly listing and sold CSVs, the school district shapefile bundle, and `private_preprocessing_overrides.json` from the project team. Place the CSVs in `Listing csv/` and `Sold csv/`, the shapefile bundle in `DistrictAreas2425/`, and the overrides file in the repository root. Do not commit these files to the public repository.

2. From the repository root, install the Python dependencies. Use the model-export environment’s package versions when loading the saved artifacts.

   ```bash
   python -m pip install jupyter matplotlib numpy pandas scikit-learn geopandas seaborn statsmodels joblib lightgbm xgboost streamlit requests
   ```

3. Open the notebooks in Jupyter or VS Code. Replace any machine-specific absolute paths with paths to your local repository, and run the notebooks from the repository root in this order:

- [02_preprocessing.ipynb](02_preprocessing.ipynb)
- [03_baseline_model.ipynb](03_baseline_model.ipynb)
- [04_model_comparison.ipynb](04_model_comparison.ipynb)
- [02_final_preprocessing.ipynb](02_final_preprocessing.ipynb)
- [05_advanced_models.ipynb](05_advanced_models.ipynb)
- [06_evaluation.ipynb](06_evaluation.ipynb)

## Launch the Streamlit App

**You can skip training if you have the saved artifacts.** Authorized company users can obtain `avm_models.joblib`, `avm_preprocessing.joblib`, and the `DistrictAreas2425/` shapefile bundle from the project team. Place them alongside [app.py](app.py) in the repository root. The app does not require the raw MLS data or the preprocessing overrides file.

With the dependencies installed, run this from the repository root:

```bash
python -m streamlit run app.py
```

Enter the property address and details to get an estimate. Address lookup sends the entered address to the U.S. Census Geocoder on submission; manual coordinates are also supported. The app applies the saved preprocessing and checks feature names and order against both fitted models before predicting. The result is an estimate, not an appraisal or a prediction interval.
