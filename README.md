# Ford Used Car Price Prediction

An end-to-end Machine Learning project that explores Ford used-car data, prepares the dataset, trains a regression model, and provides an interactive web app for estimating a car's price.

## Live Demo

After deployment, add your Streamlit Community Cloud URL here:

**Live App:** `https://ford-price-studio.streamlit.app/`

## Project Overview

The goal of this project is to estimate the price of a used Ford car based on features such as its model, year, transmission, mileage, fuel type, tax, fuel efficiency (MPG), and engine size.

The repository is organised into two main parts:

- **`notebook/`** — dataset and Jupyter Notebook containing the analysis and model-development workflow.
- **`deployment/`** — Streamlit application, trained model pipeline, and files required to run or deploy the app.

## Repository Structure

```text
ford-price-prediction/
├── deployment/
│   ├── app.py
│   ├── train_model.py
│   ├── requirements.txt
│   ├── README.md
│   └── artifacts/
│       ├── ford_price_pipeline.joblib
│       └── model_metadata.json
│
├── notebook/
│   ├── Ford_Model.ipynb
│   └── ford.csv
│
├── .gitignore
└── README.md
```


## Dataset

The dataset contains used-car listings with the following features:

| Feature | Description |
|---|---|
| `model` | Ford car model |
| `year` | Year of manufacture |
| `transmission` | Transmission type |
| `mileage` | Distance driven |
| `fuelType` | Fuel type |
| `tax` | Vehicle tax |
| `mpg` | Miles per gallon |
| `engineSize` | Engine capacity |
| `price` | Listed car price (target, GBP) |

The notebook documents the exploratory data analysis, data cleaning, feature preparation, and regression modelling process.

## Machine Learning Approach

- **Problem type:** Supervised Learning — Regression
- **Target:** `price`
- **Baseline model:** Linear Regression
- **Preprocessing:** Numeric features are scaled and categorical features are one-hot encoded through a scikit-learn pipeline.
- **Evaluation:** Holdout test-set evaluation using R², MAE, and RMSE.

### Baseline Test Results

| Metric | Result |
|---|---:|
| R² Score | 0.8539 |
| MAE | £1,355.30 |
| RMSE | £1,810.82 |

These results are from the project's held-out test set. They describe performance on that split and do not guarantee the error for every individual prediction.



