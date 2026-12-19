import csv
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


class TestZomatoProject(unittest.TestCase):

    def test_cleaned_dataset_exists(self):
        self.assertTrue((BASE_DIR / "data/cleaned_orders.csv").exists())

    def test_engineered_dataset_exists(self):
        self.assertTrue((BASE_DIR / "data/engineered_orders.csv").exists())

    def test_cleaned_dataset_has_11960_rows(self):
        with open(BASE_DIR / "data/cleaned_orders.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 11960)

    def test_order_ids_are_unique(self):
        with open(BASE_DIR / "data/cleaned_orders.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = [row["order_id"] for row in rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_engineered_dataset_has_120_anomalies(self):
        with open(BASE_DIR / "data/engineered_orders.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        count = sum(int(row["is_anomaly"]) for row in rows)
        self.assertEqual(count, 120)

    def test_trained_models_exist(self):
        files = [
            "cancellation_model.joblib",
            "anomaly_model.joblib",
            "delivery_time_model.joblib",
            "neural_network_challenger.pt",
            "neural_network_preprocessor.joblib",
            "neural_network_metrics.json",
        ]
        for filename in files:
            with self.subTest(model=filename):
                self.assertTrue((BASE_DIR / "models" / filename).exists())


if __name__ == "__main__":
    unittest.main()
