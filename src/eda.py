
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# 1. Set project paths
DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
CHART_DIR = REPORT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load cleaned orders
df = pd.read_csv(DATA_DIR / "cleaned_orders.csv")

df["order_ts"] = pd.to_datetime(df["order_ts"], errors="coerce")

# Separate completed orders from cancelled orders
completed = df[df["cancelled"] == 0].copy()

# 3. Calculate important business metrics
total_orders = len(df)
completed_orders = len(completed)
cancelled_orders = int((df["cancelled"] == 1).sum())

cancellation_rate = (
    cancelled_orders / total_orders * 100 if total_orders else 0
)

total_revenue = completed["order_value_inr"].sum()
average_order_value = (
    completed["order_value_inr"].mean() if len(completed) else 0
)

average_delivery_time = (
    completed["delivery_time_min"].mean() if len(completed) else 0
)

# 4. Print overall business summary
print("\nZOMATO ORDER INTELLIGENCE - EDA SUMMARY")
print("---------------------------------------")
print(f"Total orders: {total_orders}")
print(f"Completed orders: {completed_orders}")
print(f"Cancelled orders: {cancelled_orders}")
print(f"Cancellation rate: {cancellation_rate:.2f}%")
print(f"Total revenue: Rs. {total_revenue:,.2f}")
print(f"Average order value: Rs. {average_order_value:,.2f}")
print(f"Average delivery time: {average_delivery_time:.2f} minutes")

# 5. City-wise performance
city_summary = completed.groupby("city").agg(
    orders=("order_id", "count"),
    revenue=("order_value_inr", "sum"),
    average_delivery_time=("delivery_time_min", "mean")
).sort_values("revenue", ascending=False)

print("\nCITY-WISE PERFORMANCE")
print(city_summary.round(2))

# 6. Daily order trend
daily_orders = (
    df.dropna(subset=["order_ts"])
    .set_index("order_ts")
    .resample("D")["order_id"]
    .count()
)

plt.figure(figsize=(10, 5))
daily_orders.plot()
plt.title("Daily Order Trend")
plt.xlabel("Date")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(CHART_DIR / "daily_orders.png")
plt.close()

# 7. Revenue by city
plt.figure(figsize=(9, 5))
city_summary["revenue"].sort_values().plot(kind="barh")
plt.title("Revenue by City")
plt.xlabel("Revenue (INR)")
plt.ylabel("City")
plt.tight_layout()
plt.savefig(CHART_DIR / "revenue_by_city.png")
plt.close()

# 8. Delivery time distribution
delivery_times = completed["delivery_time_min"].dropna()

plt.figure(figsize=(9, 5))
plt.hist(delivery_times, bins=30)
plt.title("Delivery Time Distribution")
plt.xlabel("Delivery Time (Minutes)")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(CHART_DIR / "delivery_time_distribution.png")
plt.close()

# 9. Cancellation count by city
cancellation_by_city = (
    df[df["cancelled"] == 1]
    .groupby("city")["order_id"]
    .count()
    .sort_values()
)

plt.figure(figsize=(9, 5))
cancellation_by_city.plot(kind="barh")
plt.title("Cancelled Orders by City")
plt.xlabel("Cancelled Orders")
plt.ylabel("City")
plt.tight_layout()
plt.savefig(CHART_DIR / "cancellations_by_city.png")
plt.close()

# 10. Order value distribution for completed orders
order_values = completed["order_value_inr"].dropna()

plt.figure(figsize=(9, 5))
plt.hist(order_values, bins=30)
plt.title("Order Value Distribution")
plt.xlabel("Order Value (INR)")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(CHART_DIR / "order_value_distribution.png")
plt.close()

# 11. Save summary report
summary = f"""
ZOMATO ORDER INTELLIGENCE - EDA REPORT

Total orders: {total_orders}
Completed orders: {completed_orders}
Cancelled orders: {cancelled_orders}
Cancellation rate: {cancellation_rate:.2f}%

Total revenue: Rs. {total_revenue:,.2f}
Average order value: Rs. {average_order_value:.2f}
Average delivery time: {average_delivery_time:.2f} minutes

CITY-WISE PERFORMANCE

{city_summary.round(2).to_string()}
"""

with open(REPORT_DIR / "eda_summary.txt", "w") as file:
    file.write(summary)

print("\nEDA COMPLETED SUCCESSFULLY")
print(f"Charts saved in: {CHART_DIR}")
print(f"Summary saved in: {REPORT_DIR / 'eda_summary.txt'}")
