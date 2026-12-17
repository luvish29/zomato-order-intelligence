
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. Project paths
DATA_PATH = Path("data/engineered_orders.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

# 3. Select target and avoid data leakage
target = "cancelled"

numeric_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "order_hour",
    "day_of_week",
    "is_weekend",
    "is_late_night",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
    "avg_prep_min",
    "rating"
]

categorical_features = [
    "city_x",
    "weather",
    "payment_mode",
    "meal_period",
    "cuisine",
    "price_tier"
]

# Keep only features available in the dataset
numeric_features = [c for c in numeric_features if c in df.columns]
categorical_features = [c for c in categorical_features if c in df.columns]

features = numeric_features + categorical_features

if target not in df.columns:
    raise ValueError("Target column 'cancelled' is missing.")

if not features:
    raise ValueError("No usable model features were found.")

# Exclude rows with missing target values
df = df.dropna(subset=[target]).copy()

X = df[features]
y = df[target].astype(int)

# 4. Preprocess numeric and categorical columns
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

# 5. Create model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# 6. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Train model
model.fit(X_train, y_train)

# 8. Make predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# 9. Evaluate model
metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1_score": f1_score(y_test, predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, probabilities)
}

print("\nCANCELLATION PREDICTION MODEL")
print("=" * 40)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Features used:", len(features))

print("\nMODEL PERFORMANCE")
for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, predictions, zero_division=0))

print("CONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

# 10. Save model and evaluation results
joblib.dump(model, MODEL_DIR / "cancellation_model.joblib")

with open(MODEL_DIR / "cancellation_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved in models/cancellation_model.joblib")
print("Metrics saved in models/cancellation_metrics.json")
print("\nCANCELLATION MODEL COMPLETED")
