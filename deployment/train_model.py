"""
Optional reproducible training script.
Place ford.csv in the project root, then run: python train_model.py
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "ford.csv"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError("ford.csv not found. Put the original Ford dataset in the project root.")

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates()

group_modes = (
    df[df["engineSize"] > 0]
    .groupby(["model", "fuelType"])["engineSize"]
    .agg(lambda values: values.mode().iloc[0])
)
mask = df["engineSize"] == 0
df.loc[mask, "engineSize"] = (
    df.loc[mask].set_index(["model", "fuelType"]).index.map(group_modes)
)

df = df.drop(index=df[df["mileage"] == 1].index)
df = df[df["year"] <= 2021]
df["model"] = df["model"].str.strip()

counts = df["model"].value_counts()
rare_models = counts[counts < 20].index
df["model"] = df["model"].replace(rare_models, "Other")
df["fuelType"] = df["fuelType"].replace({"Electric": "Other"})
df = df.dropna().copy()

numeric = ["year", "mileage", "tax", "mpg", "engineSize"]
categorical = ["model", "transmission", "fuelType"]
features = ["model", "year", "transmission", "mileage", "fuelType", "tax", "mpg", "engineSize"]
X, y = df[features], df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric),
    ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression()),
])

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
metrics = {
    "r2": float(r2_score(y_test, predictions)),
    "mae": float(mean_absolute_error(y_test, predictions)),
    "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
}

# Fit the deployable model on all cleaned rows after holdout evaluation.
pipeline.fit(X, y)
joblib.dump({
    "pipeline": pipeline,
    "feature_columns": features,
    "numeric_features": numeric,
    "categorical_features": categorical,
}, ARTIFACTS / "ford_price_pipeline.joblib")

metadata = {
    "project_name": "Ford Used Car Price Predictor",
    "currency": "GBP",
    "features": features,
    "models": sorted(df["model"].unique().tolist()),
    "transmissions": sorted(df["transmission"].unique().tolist()),
    "fuel_types": sorted(df["fuelType"].unique().tolist()),
    "ranges": {
        "year": [int(df["year"].min()), int(df["year"].max())],
        "mileage": [int(df["mileage"].min()), int(df["mileage"].max())],
        "tax": [int(df["tax"].min()), int(df["tax"].max())],
        "mpg": [float(df["mpg"].min()), float(df["mpg"].max())],
        "engineSize": [float(df["engineSize"].min()), float(df["engineSize"].max())],
    },
    "holdout_metrics": metrics,
    "cleaned_rows": int(len(df)),
}
(ARTIFACTS / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print("Saved deployment artifacts to:", ARTIFACTS)
print("Holdout metrics:", metrics)
