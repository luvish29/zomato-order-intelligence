import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

DATA_DIR = Path("data")

# Load cleaned dataset
df = pd.read_csv(DATA_DIR / "cleaned_orders.csv")

# Split into training and testing datasets
train, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

# Save original split datasets
train.to_csv(DATA_DIR / "train.csv", index=False)
test.to_csv(DATA_DIR / "test.csv", index=False)

# Columns requiring imputation
numeric_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load"
]

categorical_columns = ["weather"]

# Fit imputers on training data only
numeric_imputer = SimpleImputer(strategy="median")
categorical_imputer = SimpleImputer(strategy="most_frequent")

train[numeric_columns] = numeric_imputer.fit_transform(
    train[numeric_columns]
)
test[numeric_columns] = numeric_imputer.transform(
    test[numeric_columns]
)

train[categorical_columns] = categorical_imputer.fit_transform(
    train[categorical_columns]
)
test[categorical_columns] = categorical_imputer.transform(
    test[categorical_columns]
)

# Save imputed datasets
train.to_csv(DATA_DIR / "train_imputed.csv", index=False)
test.to_csv(DATA_DIR / "test_imputed.csv", index=False)

print("PART A SPLIT AND IMPUTATION COMPLETED")
print("------------------------------------")
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Training missing values:", train.isna().sum().sum())
print("Testing missing values:", test.isna().sum().sum())
print("All four datasets saved successfully.")

