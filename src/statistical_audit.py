import pandas as pd
import json
from pathlib import Path
from scipy import stats

DATA_DIR = Path("data")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "train.csv")

numeric_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min"
]

# Basic statistical summary
summary = df[numeric_columns].describe().round(2)

print("\nSTATISTICAL SUMMARY")
print(summary)

# Outlier detection using IQR
outlier_report = {}

for column in numeric_columns:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    flags = (df[column] < lower) | (df[column] > upper)

    df[f"{column}_outlier"] = flags.astype(int)

    outlier_report[column] = {
        "lower_bound": round(float(lower), 2),
        "upper_bound": round(float(upper), 2),
        "outlier_count": int(flags.sum())
    }

# Statistical correlation
correlation = df[numeric_columns].corr().round(3)

# Pearson correlation test between distance and delivery time
valid = df[["distance_km", "delivery_time_min"]].dropna()

pearson_r, pearson_p = stats.pearsonr(
    valid["distance_km"],
    valid["delivery_time_min"]
)
# Mann-Whitney U test: delivery time by cancellation status
completed = df.loc[df["cancelled"] == 0, "delivery_time_min"].dropna()
cancelled = df.loc[df["cancelled"] == 1, "delivery_time_min"].dropna()

u_stat, u_p = stats.mannwhitneyu(
    completed, cancelled, alternative="two-sided"
)

# Chi-square test: city and cancellation association
contingency = pd.crosstab(df["city"], df["cancelled"])
chi2, chi_p, dof, expected = stats.chi2_contingency(contingency)
# Save results
df.to_csv(DATA_DIR / "train_with_outlier_flags.csv", index=False)

summary.to_csv(REPORT_DIR / "statistical_summary.csv")
correlation.to_csv(REPORT_DIR / "correlation_matrix.csv")

report = {
    "training_rows": len(df),
    "outlier_detection": outlier_report,
    "distance_delivery_pearson_r": round(float(pearson_r), 4),
    "distance_delivery_p_value": float(pearson_p),
    "mann_whitney_u_statistic": float(u_stat),
    "mann_whitney_p_value": float(u_p),
    "chi_square_statistic": float(chi2),
    "chi_square_p_value": float(chi_p),
    "chi_square_degrees_of_freedom": int(dof),},
with open(REPORT_DIR / "statistical_audit.json", "w") as file:
    json.dump(report, file, indent=4)

print("\nSTATISTICAL AUDIT COMPLETED")
print("Outlier flags saved.")
print("Statistical reports saved.")
print("\nPearson correlation:", round(pearson_r, 4))
print("P-value:", pearson_p)
