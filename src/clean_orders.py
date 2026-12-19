
import json
from pathlib import Path

import pandas as pd


# Project folders
DATA_DIR = Path("data")

# Load original datasets
orders = pd.read_csv(DATA_DIR / "orders.csv")
anomalies = pd.read_csv(DATA_DIR / "anomaly_truth.csv")

original_rows = len(orders)

# 1. Remove exact duplicate records
duplicate_rows = int(orders.duplicated().sum())
orders = orders.drop_duplicates().copy()

# 2. Clean order values (remove INR, commas and currency symbols)
orders["order_value_inr"] = (
    orders["order_value_inr"]
    .astype(str)
    .str.replace(r"(?i)INR", "", regex=True)
    .str.replace("₹", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

orders["order_value_inr"] = pd.to_numeric(
    orders["order_value_inr"], errors="coerce"
)

# 3. Convert timestamps into a consistent datetime format
orders["order_ts"] = pd.to_datetime(
    orders["order_ts"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

if orders["order_ts"].isna().any():
    raise ValueError("Some order timestamps could not be parsed.")

# 4. Standardise city names
orders["city"] = orders["city"].astype("string").str.strip().str.lower()

city_names = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "delhi": "Delhi",
    "mumbai": "Mumbai",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

orders["city"] = orders["city"].map(city_names).fillna(orders["city"])

# 5. Convert numeric columns
numeric_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min"
]

for column in numeric_columns:
    orders[column] = pd.to_numeric(orders[column], errors="coerce")

# 6. Remove impossible records
impossible_mask = (
    (orders["items"] <= 0) |
    (orders["distance_km"] < 0)
)

impossible_rows_removed = int(impossible_mask.sum())
orders = orders.loc[~impossible_mask].copy()

# Mark other invalid numeric values as missing
invalid_rules = {
    "order_value_inr": orders["order_value_inr"] <= 0,
    "distance_km": orders["distance_km"] == 0,
    "prep_time_min": orders["prep_time_min"] <= 0,
    "rider_load": orders["rider_load"] < 0,
    "delivery_time_min": orders["delivery_time_min"] <= 0
}

for column, invalid_mask in invalid_rules.items():
    orders.loc[invalid_mask, column] = pd.NA
# 7. Clean weather categories
orders["weather"] = (
    orders["weather"]
    .astype("string")
    .str.strip()
    .str.lower()
)

orders["weather"] = orders["weather"].replace({
    "": pd.NA,
    "na": pd.NA
})

# 8. Record missing-value indicators
columns_to_track = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "weather"
]

for column in columns_to_track:
    orders[f"{column}_was_missing"] = (
        orders[column].isna().astype(int)
    )

# 9. Add anomaly labels using the supplied truth dataset
anomaly_ids = anomalies["order_id"].dropna().unique()

orders["is_anomaly"] = (
    orders["order_id"].isin(anomaly_ids).astype(int)
)

# 10. Check for conflicting duplicate order IDs
conflicting_ids = int(
    orders["order_id"].duplicated().sum()
)

if conflicting_ids > 0:
    raise ValueError(
        "Conflicting duplicate order IDs found. "
        "Please investigate before continuing."
    )

# 11. Save cleaned dataset
output_file = DATA_DIR / "cleaned_orders.csv"
orders.to_csv(output_file, index=False)

# 12. Create a cleaning report
report = {
    "original_rows": int(original_rows),
    "exact_duplicate_rows_removed": duplicate_rows,
    "cleaned_rows": int(len(orders)),
    "remaining_duplicate_order_ids": conflicting_ids,
    "anomaly_rows_labelled": int(orders["is_anomaly"].sum()),
    "missing_values_after_cleaning": {
        column: int(count)
        for column, count in orders.isna().sum().items()
        if count > 0
    },
    "cleaned_columns": list(orders.columns)
}

with open(DATA_DIR / "cleaning_report.json", "w") as file:
    json.dump(report, file, indent=4)

# 13. Display results
print("\nDATA CLEANING COMPLETED")
print("-----------------------")
print(f"Original rows: {original_rows}")
print(f"Exact duplicates removed: {duplicate_rows}")
print(f"Cleaned rows: {len(orders)}")
print(f"Anomaly rows labelled: {orders['is_anomaly'].sum()}")
print(f"Remaining duplicate order IDs: {conflicting_ids}")
print(f"\nCleaned dataset saved to: {output_file}")
print("Cleaning report saved to: data/cleaning_report.json")
print("\nRemaining missing values:")
print(orders.isna().sum()[orders.isna().sum() > 0])
