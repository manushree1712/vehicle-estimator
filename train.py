"""Train and compare AutoValue regressors from local vehicle CSV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from utils.preprocessing import (
    NUMERIC_FEATURES,
    TARGET,
    DatasetError,
    available_features,
    load_vehicle_data,
)


ROOT = Path(__file__).resolve().parent
DATASETS = {"car": ROOT / "dataset" / "cars.csv", "bike": ROOT / "dataset" / "bikes.csv"}
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42


def build_pipeline(features: list[str], model_name: str) -> Pipeline:
    numeric = [column for column in features if column in NUMERIC_FEATURES]
    categorical = [column for column in features if column not in NUMERIC_FEATURES]

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if model_name == "Linear Regression":
        numeric_steps.append(("scaler", StandardScaler()))
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))

    preprocess = ColumnTransformer(transformers=transformers, remainder="drop")
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, min_samples_leaf=2),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    return Pipeline([("preprocessor", preprocess), ("regressor", estimators[model_name])])


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    r_squared = None
    if len(actual) >= 2 and np.unique(actual).size >= 2:
        r_squared = float(r2_score(actual, predicted))
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": r_squared,
    }


def _feature_importance(pipeline: Pipeline) -> tuple[list[str], list[float]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    try:
        names = preprocessor.get_feature_names_out().tolist()
    except (AttributeError, ValueError):
        return [], []
    if hasattr(regressor, "feature_importances_"):
        values = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        values = np.abs(np.asarray(regressor.coef_)).reshape(-1)
    else:
        return [], []
    if len(names) != len(values):
        return [], []
    return names, [float(value) for value in values]


def train_vehicle(vehicle: str, dataset_path: str | Path | None = None) -> dict[str, Any]:
    if vehicle not in DATASETS:
        raise ValueError("Vehicle must be either 'car' or 'bike'.")
    path = Path(dataset_path) if dataset_path else DATASETS[vehicle]
    if not path.is_absolute():
        path = ROOT / path
    if path.name.lower() == "interface_sample.csv":
        raise DatasetError(
            "interface_sample.csv is illustrative only and cannot be used for model training."
        )

    data = load_vehicle_data(path)
    features = available_features(data)
    if len(data) < 10:
        raise DatasetError(
            f"At least 10 usable rows are required for separate train, validation, and test sets; "
            f"only {len(data)} remain."
        )
    x = data[features]
    y = data[TARGET].to_numpy(dtype=float)

    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation, y_train_validation, test_size=0.25, random_state=RANDOM_STATE
    )

    validation_results = {}
    validation_residuals = {}
    for model_name in ("Linear Regression", "Decision Tree", "Random Forest"):
        pipeline = build_pipeline(features, model_name)
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_validation)
        validation_results[model_name] = _metrics(y_validation, predicted)
        validation_residuals[model_name] = np.abs(y_validation - predicted)

    selected_name = min(
        validation_results, key=lambda name: validation_results[name]["mae"]
    )
    selected_pipeline = build_pipeline(features, selected_name)
    selected_pipeline.fit(x_train_validation, y_train_validation)
    test_predictions = selected_pipeline.predict(x_test)
    test_metrics = _metrics(y_test, test_predictions)
    range_error = float(np.quantile(validation_residuals[selected_name], 0.9))

    feature_options: dict[str, list[str]] = {}
    for feature in features:
        if feature not in NUMERIC_FEATURES:
            feature_options[feature] = sorted(
                data[feature].dropna().astype(str).unique().tolist()
            )

    feature_bounds = {}
    for feature in features:
        if feature in NUMERIC_FEATURES:
            feature_bounds[feature] = {
                "minimum": float(data[feature].min()),
                "maximum": float(data[feature].max()),
            }

    importance_names, importance_values = _feature_importance(selected_pipeline)
    artifact = {
        "vehicle": vehicle,
        "pipeline": selected_pipeline,
        "features": features,
        "model_name": selected_name,
        "metrics": test_metrics,
        "validation_metrics": validation_results,
        "range_error": range_error,
        "feature_options": feature_options,
        "feature_bounds": feature_bounds,
        "feature_importance_names": importance_names,
        "feature_importance_values": importance_values,
        "test_actual": [float(value) for value in y_test],
        "test_predicted": [float(value) for value in test_predictions],
        "training_rows": int(len(data)),
        "dataset_name": path.name,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODEL_DIR / f"{vehicle}_model.joblib"
    joblib.dump(artifact, output_path)

    print(f"\n{vehicle.title()} model saved: {output_path}")
    print(f"Usable rows: {len(data)} | Features: {', '.join(features)}")
    print(f"Selected model (validation MAE): {selected_name}")
    print("Validation model comparison (INR):")
    print(json.dumps(validation_results, indent=2))
    print("Held-out test metrics:")
    print(json.dumps(test_metrics, indent=2))
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vehicle", choices=("car", "bike", "all"), default="all",
        help="Choose the dataset to train (default: all available vehicle datasets).",
    )
    parser.add_argument("--dataset", help="Optional custom CSV path for one selected vehicle.")
    args = parser.parse_args()

    vehicles = ("car", "bike") if args.vehicle == "all" else (args.vehicle,)
    if args.dataset and len(vehicles) != 1:
        parser.error("--dataset can only be used with --vehicle car or --vehicle bike.")

    failures = []
    for vehicle in vehicles:
        dataset_path = args.dataset if args.dataset else DATASETS[vehicle]
        if not Path(dataset_path).is_absolute():
            dataset_path = ROOT / dataset_path
        try:
            train_vehicle(vehicle, dataset_path)
        except (FileNotFoundError, DatasetError, ValueError) as error:
            failures.append(f"{vehicle.title()}: {error}")
            print(f"\n{vehicle.title()} training skipped: {error}")
    if failures and len(failures) == len(vehicles):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
