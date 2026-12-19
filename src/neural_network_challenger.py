import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths and reproducibility
DATA = Path("data")
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

# Use the exact Part A train/test split
df = pd.read_csv(DATA / "engineered_orders.csv")
train_ids = set(pd.read_csv(DATA / "train.csv")["order_id"])
test_ids = set(pd.read_csv(DATA / "test.csv")["order_id"])

train_df = df[df["order_id"].isin(train_ids)].copy()
test_df = df[df["order_id"].isin(test_ids)].copy()

# Remove identifiers, target, and leakage-prone fields
excluded = [
    "order_id", "customer_id", "restaurant_id",
    "delivery_time_min", "cancelled", "is_anomaly",
    "delivery_time_min_was_missing", "city_y"
]

X = train_df.drop(columns=excluded)
X_test = test_df.drop(columns=excluded)

y = train_df["delivery_time_min"].to_numpy(dtype=np.float32)
y_test = test_df["delivery_time_min"].to_numpy(dtype=np.float32)

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

# Split training data for early stopping
X_fit, X_val, y_fit, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42
)

# Preprocessing is fitted only on the training subset
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

X_fit = preprocessor.fit_transform(X_fit).astype(np.float32)
X_val = preprocessor.transform(X_val).astype(np.float32)
X_test = preprocessor.transform(X_test).astype(np.float32)

# Standardize target using training subset only
y_mean = float(y_fit.mean())
y_std = float(y_fit.std())
y_std = y_std if y_std > 0 else 1.0

y_fit_scaled = (y_fit - y_mean) / y_std
y_val_scaled = (y_val - y_mean) / y_std

# PyTorch device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("Training device:", device)

# Neural network
class ETANetwork(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.layers(x)


model = ETANetwork(X_fit.shape[1]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
loss_function = nn.MSELoss()

X_fit_t = torch.tensor(X_fit, dtype=torch.float32, device=device)
X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

y_fit_t = torch.tensor(
    y_fit_scaled.reshape(-1, 1), dtype=torch.float32, device=device
)
y_val_t = torch.tensor(
    y_val_scaled.reshape(-1, 1), dtype=torch.float32, device=device
)

# Training with early stopping
best_loss = float("inf")
best_state = None
patience = 20
wait = 0

for epoch in range(200):
    model.train()
    optimizer.zero_grad()

    predictions = model(X_fit_t)
    loss = loss_function(predictions, y_fit_t)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = loss_function(model(X_val_t), y_val_t).item()

    if val_loss < best_loss:
        best_loss = val_loss
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        wait = 0
    else:
        wait += 1

    if (epoch + 1) % 20 == 0:
        print(
            f"Epoch {epoch + 1}: "
            f"training_loss={loss.item():.4f}, "
            f"validation_loss={val_loss:.4f}"
        )

    if wait >= patience:
        print("Early stopping triggered.")
        break

# Restore best model and evaluate on untouched test set
model.load_state_dict(best_state)
model.eval()

with torch.no_grad():
    predictions_scaled = model(X_test_t).cpu().numpy().ravel()

predictions = predictions_scaled * y_std + y_mean

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

metrics = {
    "model": "PyTorch ETA Neural Network",
    "training_rows": len(X_fit),
    "validation_rows": len(X_val),
    "testing_rows": len(X_test),
    "device": str(device),
    "epochs_completed": epoch + 1,
    "best_validation_loss": best_loss,
    "mae": float(mae),
    "rmse": float(rmse),
    "r2": float(r2)
}

# Save model, preprocessing and evaluation
torch.save({
    "state_dict": model.state_dict(),
    "input_size": X_fit.shape[1],
    "y_mean": y_mean,
    "y_std": y_std
}, MODELS / "neural_network_challenger.pt")

joblib.dump(
    preprocessor,
    MODELS / "neural_network_preprocessor.joblib"
)

with open(MODELS / "neural_network_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nNEURAL NETWORK RESULTS")
print(json.dumps(metrics, indent=4))
