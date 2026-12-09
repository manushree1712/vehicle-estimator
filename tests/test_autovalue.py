from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import train
from utils.preprocessing import DatasetError, clean_vehicle_data
from utils.prediction import classify_deal, estimate_price, load_model_artifact


class PreprocessingTests(unittest.TestCase):
    def test_cleans_duplicates_and_converts_legacy_car_prices_to_inr(self):
        source = pd.DataFrame(
            {
                "Car_Name": ["Maker Sedan", "Maker Sedan", "Other Hatch"],
                "Year": [2020, 2020, 2019],
                "Selling_Price": [5.0, 5.0, 4.0],
                "Driven_Kms": [20_000, 20_000, 30_000],
            }
        )
        cleaned = clean_vehicle_data(source)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.loc[0, "price_inr"], 500_000)
        self.assertEqual(cleaned.loc[0, "brand"], "Maker")

    def test_drops_invalid_targets_but_keeps_missing_predictors_for_imputation(self):
        source = pd.DataFrame(
            {"price_inr": [100_000, 0, np.nan], "year": [2020, 2019, 2018], "fuel": ["Petrol", "Diesel", ""]}
        )
        cleaned = clean_vehicle_data(source)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["price_inr"], 100_000)

    def test_used_bike_schema_maps_age_power_city_and_kilometres(self):
        source = pd.DataFrame(
            {
                "bike_name": ["Roadster 150cc"],
                "price": [75_000],
                "city": ["Pune"],
                "kms_driven": [12_000],
                "owner": ["First Owner"],
                "age": [4],
                "power": [150],
                "brand": ["Example Motors"],
            }
        )
        cleaned = clean_vehicle_data(source)
        self.assertEqual(
            train.available_features(cleaned),
            ["brand", "age", "km_driven", "power", "owner", "city"],
        )
        self.assertEqual(cleaned.loc[0, "price_inr"], 75_000)


class PredictionTests(unittest.TestCase):
    def test_estimate_and_deal_status_use_the_estimated_range(self):
        class FixedPipeline:
            def predict(self, frame):
                return np.array([100_000.0])

        artifact = {
            "pipeline": FixedPipeline(),
            "features": ["year"],
            "range_error": 10_000,
        }
        estimate = estimate_price(artifact, {"year": 2020})
        self.assertEqual(estimate, {"predicted": 100_000, "minimum": 90_000, "maximum": 110_000})
        self.assertEqual(classify_deal(100_000, estimate)["status"], "FAIR DEAL")
        self.assertEqual(classify_deal(120_000, estimate)["status"], "HIGH PRICE")
        low = classify_deal(80_000, estimate)
        self.assertEqual(low["status"], "LOW PRICE")
        self.assertIn("not automatically a good deal", low["explanation"])

    def test_sample_file_is_rejected_as_training_input(self):
        with self.assertRaises(DatasetError):
            train.train_vehicle("car", "dataset/interface_sample.csv")


class TrainingWorkflowTests(unittest.TestCase):
    def test_constant_test_targets_report_unavailable_r2_without_breaking_table(self):
        metrics = train._metrics(np.array([100.0, 100.0]), np.array([90.0, 110.0]))
        self.assertIsNone(metrics["r2"])
        rendered = pd.DataFrame([metrics]).style.format(
            {"mae": "₹{:,.0f}", "rmse": "₹{:,.0f}", "r2": "{:.3f}"},
            na_rep="N/A",
        ).to_html()
        self.assertIn("N/A", rendered)

    def test_car_and_bike_models_train_independently_on_test_fixtures(self):
        rows = 30
        data = pd.DataFrame(
            {
                "price_inr": np.linspace(60_000, 180_000, rows),
                "year": np.arange(1995, 1995 + rows),
                "km_driven": np.arange(rows) * 1_000,
                "brand": ["MakerA" if index % 2 == 0 else "MakerB" for index in range(rows)],
                "fuel": ["Petrol"] * rows,
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            car_path = root / "car.csv"
            bike_path = root / "bike.csv"
            data.to_csv(car_path, index=False)
            data.to_csv(bike_path, index=False)
            with patch.object(train, "MODEL_DIR", root / "models"):
                car_artifact = train.train_vehicle("car", car_path)
                bike_artifact = train.train_vehicle("bike", bike_path)

            self.assertEqual(car_artifact["vehicle"], "car")
            self.assertEqual(bike_artifact["vehicle"], "bike")
            self.assertEqual(car_artifact["features"], ["brand", "year", "km_driven", "fuel"])
            self.assertTrue((root / "models" / "car_model.joblib").is_file())
            self.assertTrue((root / "models" / "bike_model.joblib").is_file())
            for vehicle in ("car", "bike"):
                loaded = load_model_artifact(root / "models" / f"{vehicle}_model.joblib")
                inputs = {
                    "brand": loaded["feature_options"]["brand"][0],
                    "year": 2015,
                    "km_driven": 10_000,
                    "fuel": loaded["feature_options"]["fuel"][0],
                }
                self.assertGreater(estimate_price(loaded, inputs)["predicted"], 0)


if __name__ == "__main__":
    unittest.main()
