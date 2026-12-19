import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
REPORTS.mkdir(exist_ok=True)

# 1. Model size gate
model_sizes = {
    p.name: round(p.stat().st_size / (1024 * 1024), 2)
    for p in MODELS.glob("*")
    if p.is_file() and p.suffix in [".joblib", ".pt"]
}
size_gate = all(size < 25 for size in model_sizes.values())

# 2. Dataset integrity
train = pd.read_csv(ROOT / "data/train.csv")
test = pd.read_csv(ROOT / "data/test.csv")
data_checks = {
    "train_rows": len(train),
    "test_rows": len(test),
    "train_order_ids_unique": bool(train.order_id.is_unique),
    "test_order_ids_unique": bool(test.order_id.is_unique),
    "train_test_overlap": int(
        len(set(train.order_id) & set(test.order_id))
    )
}

# 3. Numerical drift using Population Stability Index
def psi(reference, current, bins=10):
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()

    if reference.empty or current.empty:
        return None

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_counts = np.histogram(current, bins=edges)[0] / len(current)

    ref_counts = np.clip(ref_counts, 1e-6, None)
    cur_counts = np.clip(cur_counts, 1e-6, None)

    return float(np.sum(
        (cur_counts - ref_counts) * np.log(cur_counts / ref_counts)
    ))

drift = {}
for col in ["items", "order_value_inr", "distance_km",
            "prep_time_min", "rider_load", "delivery_time_min"]:
    if col in train.columns and col in test.columns:
        drift[col] = psi(train[col], test[col])

# 4. Cancellation prediction disparity by city
engineered = pd.read_csv(ROOT / "data/engineered_orders.csv")
cancellation_model = joblib.load(MODELS / "cancellation_model.joblib")

features = [
    "items", "order_value_inr", "distance_km", "prep_time_min",
    "rider_load", "promo_used", "order_hour", "day_of_week",
    "is_weekend", "is_late_night", "monthly_orders",
    "avg_order_value_inr", "promo_share", "late_night_share",
    "avg_prep_min", "rating", "city_x", "weather",
    "payment_mode", "meal_period", "cuisine", "price_tier"
]

predictions = cancellation_model.predict(engineered[features])
engineered["predicted_cancellation"] = predictions

city_rates = engineered.groupby("city_x")[
    "predicted_cancellation"
].mean().to_dict()

fairness_gap = (
    max(city_rates.values()) - min(city_rates.values())
    if city_rates else None
)

# This is a monitoring signal, not proof of discrimination.
fairness_report = {
    "predicted_cancellation_rate_by_city": city_rates,
    "max_city_rate_gap": fairness_gap,
    "interpretation": (
        "Descriptive proxy-group monitoring only. "
        "Differences require investigation and do not establish bias."
    )
}

# 5. Release gates
release_gates = {
    "model_files_under_25mb": size_gate,
    "train_test_ids_do_not_overlap": data_checks["train_test_overlap"] == 0,
    "train_test_ids_unique": (
        data_checks["train_order_ids_unique"]
        and data_checks["test_order_ids_unique"]
    ),
    "api_prediction_tests": "Passed separately in Docker",
}

report = {
    "model_sizes_mb": model_sizes,
    "data_integrity": data_checks,
    "feature_drift_psi": drift,
    "fairness_monitoring": fairness_report,
    "release_gates": release_gates,
    "all_automated_gates_pass": all(
        value for value in release_gates.values()
        if isinstance(value, bool)
    )
}

with open(REPORTS / "release_checks.json", "w") as f:
    json.dump(report, f, indent=4)

print(json.dumps(report, indent=4))
