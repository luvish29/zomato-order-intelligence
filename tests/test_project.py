import csv
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


class TestZomatoProject(unittest.TestCase):

    def test_cleaned_dataset_exists(self):
        self.assertTrue((BASE_DIR / "data/cleaned_orders.csv").exists())

    def test_engineered_dataset_exists(self):
        self.assertTrue((BASE_DIR / "data/engineered_orders.csv").exists())

    def test_cleaned_dataset_has_12000_rows(self):
        with open(BASE_DIR / "data/cleaned_orders.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 12000)

    def test_order_ids_are_unique(self):
        with open(BASE_DIR / "data/cleaned_orders.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        order_ids = [row["order_id"] for row in rows]
        self.assertEqual(len(order_ids), len(set(order_ids)))

    def test_engineered_dataset_has_120_anomalies(self):
        with open(BASE_DIR / "data/engineered_orders.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        anomaly_count = sum(int(row["is_anomaly"]) for row in rows)
        self.assertEqual(anomaly_count, 120)

    def test_trained_models_exist(self):
        model_files = [
            "cancellation_model.joblib",
            "anomaly_model.joblib",
            "delivery_time_model.joblib"
        ]
        for model in model_files:
            with self.subTest(model=model):
                self.assertTrue((BASE_DIR / "models" / model).exists())


if __name__ == "__main__":
    unittest.main()
