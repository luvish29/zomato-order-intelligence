
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Paths
DATA_PATH = Path("data/engineered_orders.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# 2. Load data
df = pd.read_csv(DATA_PATH)

target = "delivery_time_min"

if target not in df.columns:
    raise ValueError(f"Missing target column: {target}")

# 3. Remove target, identifiers and outcome-leakage columns
excluded = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_anomaly"
]

X = df.drop(columns=excluded, errors="ignore")
y = pd.to_numeric(df[target], errors="coerce")

# Remove rows with missing target
valid = y.notna() & (y > 0)
X = X.loc[valid].copy()
y = y.loc[valid].copy()

# Remove entirely empty columns
X = X.dropna(axis=1, how="all")

# Remove datetime columns
datetime_cols = X.select_dtypes(include=["datetime", "datetimetz"]).columns
X = X.drop(columns=datetime_cols)

# 4. Identify feature types
numeric_features = X.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

if not numeric_features and not categorical_features:
    raise ValueError("No usable features found.")

# 5. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 6. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 7. Build and train model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

# 8. Evaluate
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nDELIVERY TIME PREDICTION MODEL")
print("-" * 35)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", round(mae, 2), "minutes")
print("RMSE:", round(rmse, 2), "minutes")
print("R2 Score:", round(r2, 4))

# 9. Save model and metrics
joblib.dump(model, MODEL_DIR / "delivery_time_model.joblib")

metrics = {
    "mae_minutes": float(mae),
    "rmse_minutes": float(rmse),
    "r2_score": float(r2),
    "training_records": len(X_train),
    "testing_records": len(X_test)
}

with open(MODEL_DIR / "delivery_time_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved: models/delivery_time_model.joblib")
print("Metrics saved: models/delivery_time_metrics.json")
print("\nDELIVERY TIME MODEL COMPLETED")
