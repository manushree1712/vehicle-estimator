"""Model artifact loading and price estimation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class ModelArtifactError(RuntimeError):
    """Raised when a trained model artifact is missing or malformed."""


def load_model_artifact(path: str | Path) -> dict[str, Any]:
    """Load an AutoValue artifact from the local models directory."""
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"No trained model found at {artifact_path}. Add its dataset and run `python train.py`."
        )
    try:
        artifact = joblib.load(artifact_path)
    except (OSError, EOFError, ValueError, KeyError) as error:
        raise ModelArtifactError(f"Could not load {artifact_path.name}: {error}") from error
    required = {"pipeline", "features", "model_name", "metrics", "range_error"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ModelArtifactError(
            f"{artifact_path.name} is not a compatible AutoValue model. Retrain it with `python train.py`."
        )
    return artifact


def estimate_price(artifact: dict[str, Any], inputs: dict[str, Any]) -> dict[str, float]:
    """Return the predicted price and validation-error interval, all in INR."""
    features = artifact["features"]
    missing = [feature for feature in features if feature not in inputs]
    if missing:
        raise ValueError(f"Missing required prediction inputs: {', '.join(missing)}")
    row = pd.DataFrame([{feature: inputs[feature] for feature in features}], columns=features)
    try:
        predicted = float(artifact["pipeline"].predict(row)[0])
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Could not estimate a price from these inputs: {error}") from error
    if not pd.notna(predicted):
        raise ValueError("The model returned an invalid price. Check the input values and retrain.")
    margin = max(0.0, float(artifact["range_error"]))
    fair_price = max(0.0, predicted)
    return {
        "predicted": fair_price,
        "minimum": max(0.0, fair_price - margin),
        "maximum": fair_price + margin,
    }


def classify_deal(asking_price: float, estimate: dict[str, float]) -> dict[str, str | float]:
    """Classify an asking price against the model's estimated range."""
    if asking_price <= 0:
        raise ValueError("Seller asking price must be greater than zero.")
    difference = asking_price - estimate["predicted"]
    if estimate["minimum"] <= asking_price <= estimate["maximum"]:
        status = "FAIR DEAL"
        explanation = "The asking price is within the model's estimated fair-price range."
    elif asking_price > estimate["maximum"]:
        status = "HIGH PRICE"
        explanation = "The asking price is above the model's estimated fair-price range."
    else:
        status = "LOW PRICE"
        explanation = (
            "The asking price is below the model's estimated fair-price range. A low price "
            "is not automatically a good deal—check condition, documents, and service history."
        )
    return {"status": status, "difference": difference, "explanation": explanation}
