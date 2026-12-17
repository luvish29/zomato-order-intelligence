
from pathlib import Path
import pandas as pd

# 1. Set project paths
DATA_DIR = Path("data")

# 2. Load datasets
orders = pd.read_csv(DATA_DIR / "cleaned_orders.csv")
customers = pd.read_csv(DATA_DIR / "customers.csv")
restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")
anomalies = pd.read_csv(DATA_DIR / "anomaly_truth.csv")

# 3. Extract date and time features
orders["order_ts"] = pd.to_datetime(
    orders["order_ts"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

orders["order_hour"] = orders["order_ts"].dt.hour
orders["order_day"] = orders["order_ts"].dt.day
orders["order_month"] = orders["order_ts"].dt.month
orders["day_of_week"] = orders["order_ts"].dt.dayofweek

orders["is_weekend"] = (
    orders["day_of_week"] >= 5
).astype(int)

orders["is_late_night"] = (
    (orders["order_hour"] >= 22) |
    (orders["order_hour"] < 5)
).astype(int)

# 4. Create meal period feature
def get_meal_period(hour):
    if pd.isna(hour):
        return "Unknown"
    elif 5 <= hour < 11:
        return "Breakfast"
    elif 11 <= hour < 16:
        return "Lunch"
    elif 16 <= hour < 19:
        return "Snacks"
    elif 19 <= hour < 23:
        return "Dinner"
    else:
        return "Late Night"

orders["meal_period"] = orders["order_hour"].apply(
    get_meal_period
)

# 5. Create order value per item
orders["order_value_per_item"] = (
    orders["order_value_inr"] /
    orders["items"].replace(0, pd.NA)
)

# 6. Merge customer information
orders = orders.merge(
    customers,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

# 7. Merge restaurant information
orders = orders.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    validate="many_to_one"
)

# 8. Keep existing anomaly labels
orders["is_anomaly"] = (
    orders["is_anomaly"].fillna(0).astype(int)
)

# 9. Remove fields that should not be used as model features
# refund_issued can reveal cancellation information.
orders = orders.drop(
    columns=["refund_issued", "order_ts"],
    errors="ignore"
)

# 10. Save engineered dataset
output_file = DATA_DIR / "engineered_orders.csv"
orders.to_csv(output_file, index=False)

# 11. Display results
print("\nFEATURE ENGINEERING COMPLETED")
print("--------------------------------")
print(f"Total records: {len(orders)}")
print(f"Total columns: {len(orders.columns)}")
print(f"Anomaly records: {orders['is_anomaly'].sum()}")
print(f"Missing customer IDs: {orders['monthly_orders'].isna().sum()}")
print(f"Missing restaurant ratings: {orders['rating'].isna().sum()}")
print(f"\nDataset saved to: {output_file}")

print("\nNew features created:")
print("1. Order hour")
print("2. Order day and month")
print("3. Day of week")
print("4. Weekend indicator")
print("5. Late-night indicator")
print("6. Meal period")
print("7. Order value per item")
print("8. Customer information")
print("9. Restaurant information")
print("10. Anomaly labels")
