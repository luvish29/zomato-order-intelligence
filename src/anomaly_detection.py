
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# 1. Project paths
DATA_PATH = Path("data/engineered_orders.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

target = "is_anomaly"

if target not in df.columns:
    raise ValueError("is_anomaly column is missing.")

# 3. Remove identifiers, target, and outcome fields
excluded = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "is_anomaly",
    "cancelled",
    "delivery_time_min",
    "refund_issued"
]

X = df.drop(columns=excluded, errors="ignore")
y = df[target].fillna(0).astype(int)

# 4. Keep usable numeric and categorical features
X = X.select_dtypes(include=["number", "object", "bool"])

# Remove columns that contain no useful values
X = X.dropna(axis=1, how="all")

# 5. Split data using stratification
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Separate numeric and categorical columns
numeric_features = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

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

# 7. Build anomaly classification model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# 8. Train model
model.fit(X_train, y_train)

# 9. Evaluate model
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\nANOMALY DETECTION MODEL")
print("=" * 35)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Anomaly records:", int(y.sum()))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("CONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

roc_auc = roc_auc_score(y_test, probabilities)
pr_auc = average_precision_score(y_test, probabilities)

print("\nMODEL PERFORMANCE")
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))

# 10. Save model and metrics
joblib.dump(model, MODEL_DIR / "anomaly_model.joblib")

metrics = {
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "anomaly_records": int(y.sum())
}

with open(MODEL_DIR / "anomaly_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved in models/anomaly_model.joblib")
print("Metrics saved in models/anomaly_metrics.json")
print("\nANOMALY DETECTION MODEL COMPLETED")
