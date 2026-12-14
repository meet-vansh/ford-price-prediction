# Ford Price Studio — Used Car Price Predictor

A Streamlit app that estimates the price of a used Ford car in GBP (£) using a Linear Regression model.

## Included files

```text
ford_price_deployment/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
└── artifacts/
    ├── ford_price_pipeline.joblib
    └── model_metadata.json
```

## Model details

- Estimator: Linear Regression
- Numerical preprocessing: StandardScaler
- Categorical preprocessing: OneHotEncoder (`drop='first'`, `handle_unknown='ignore'`)
- Holdout split: 80/20, `random_state=42`
- Cleaned rows: 17,805
- Test R²: 0.8539
- Test MAE: £1,355.30
- Test RMSE: £1,810.82

The displayed metrics are calculated on the held-out test set before the final model is refit on all cleaned data.

## Important limitation

This is an educational portfolio project. Estimates are not guaranteed valuations. Trim, condition, service history, options, location, seller type and current market conditions are not included in the source dataset.
