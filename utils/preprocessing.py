"""Dataset loading, cleanup, and feature discovery for AutoValue."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "price_inr"
NUMERIC_FEATURES = ("year", "age", "km_driven", "power")
FEATURE_ORDER = (
    "brand",
    "year",
    "age",
    "km_driven",
    "power",
    "fuel",
    "transmission",
    "owner",
    "city",
)

ALIASES = {
    TARGET: ("price_inr", "selling_price", "sellingprice", "price", "resale_price"),
    "year": ("year", "manufacturing_year", "model_year"),
    "age": ("age", "vehicle_age", "age_years"),
    "km_driven": ("km_driven", "driven_kms", "kms_driven", "kilometers_driven", "kilometres_driven"),
    "power": ("power", "engine_cc", "engine_capacity", "displacement"),
    "brand": ("brand", "manufacturer", "make"),
    "fuel": ("fuel", "fuel_type"),
    "transmission": ("transmission", "gearbox"),
    "owner": ("owner", "ownership", "previous_owners", "number_of_owners"),
    "city": ("city", "location"),
}


class DatasetError(ValueError):
    """Raised when a dataset cannot be used for training or analysis."""


def _column_key(value: object) -> str:
    return "".join(character for character in str(value).strip().lower() if character.isalnum())


def clean_vehicle_data(source: pd.DataFrame) -> pd.DataFrame:
    """Normalize common used-vehicle columns into AutoValue's INR schema."""
    if source.empty:
        raise DatasetError("The dataset has no rows.")

    original_columns = list(source.columns)
    key_to_column = {_column_key(column): column for column in original_columns}
    cleaned = pd.DataFrame(index=source.index)

    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            original = key_to_column.get(_column_key(alias))
            if original is not None:
                cleaned[canonical] = source[original]
                if canonical == TARGET and str(original).strip() == "Selling_Price":
                    cleaned[canonical] = pd.to_numeric(cleaned[canonical], errors="coerce") * 100_000
                break

    if "brand" not in cleaned:
        name_aliases = ("name", "car_name", "bike_name", "vehicle_name", "model")
        for alias in name_aliases:
            original = key_to_column.get(_column_key(alias))
            if original is not None:
                cleaned["brand"] = source[original].astype("string").str.strip().str.split().str[0]
                break

    if TARGET not in cleaned:
        raise DatasetError(
            "Could not find a price column. Use `price_inr` (recommended), or a supported "
            "price column such as `selling_price`."
        )

    cleaned[TARGET] = pd.to_numeric(cleaned[TARGET], errors="coerce")
    for column in NUMERIC_FEATURES:
        if column in cleaned:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    for column in FEATURE_ORDER:
        if column not in cleaned:
            continue
        if column not in NUMERIC_FEATURES:
            values = cleaned[column].astype("string").str.strip()
            cleaned[column] = values.mask(values.eq(""))

    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=[TARGET])
    cleaned = cleaned.loc[cleaned[TARGET] > 0]
    if "year" in cleaned:
        cleaned.loc[cleaned["year"] < 1900, "year"] = np.nan
    if "age" in cleaned:
        cleaned.loc[cleaned["age"] < 0, "age"] = np.nan
    if "km_driven" in cleaned:
        cleaned.loc[cleaned["km_driven"] < 0, "km_driven"] = np.nan
    if "power" in cleaned:
        cleaned.loc[cleaned["power"] <= 0, "power"] = np.nan

    feature_columns = available_features(cleaned)
    if not feature_columns:
        raise DatasetError(
            "No supported predictor columns found. Include at least one supported vehicle "
            "feature such as brand, year, age, km_driven, power, fuel, transmission, owner, or city."
        )

    cleaned = cleaned.dropna(subset=list(feature_columns), how="all")
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    if cleaned.empty:
        raise DatasetError("No usable rows remain after removing invalid prices and duplicates.")
    return cleaned


def available_features(data: pd.DataFrame) -> list[str]:
    """Return supported columns that contain at least one non-missing value."""
    return [
        column
        for column in FEATURE_ORDER
        if column in data.columns and data[column].notna().any()
    ]


def load_vehicle_data(path: str | Path) -> pd.DataFrame:
    """Read and clean a CSV vehicle dataset."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    try:
        source = pd.read_csv(dataset_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DatasetError(f"Could not read {dataset_path.name}: {error}") from error
    return clean_vehicle_data(source)
