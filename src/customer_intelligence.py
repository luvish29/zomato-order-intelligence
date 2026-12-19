import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path("data")
REPORTS = Path("reports")
MODELS = Path("models")

REPORTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# --------------------------------------------------
# 1. CUSTOMER SEGMENTATION AND PCA
# --------------------------------------------------

customers = pd.read_csv(DATA / "customers.csv")

customer_features = customers[
    [
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share"
    ]
].copy()

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X = imputer.fit_transform(customer_features)
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
customers["segment"] = kmeans.fit_predict(X_scaled)

pca = PCA(n_components=2, random_state=42)
components = pca.fit_transform(X_scaled)

customers["pca_1"] = components[:, 0]
customers["pca_2"] = components[:, 1]

customers.to_csv(DATA / "customer_segments.csv", index=False)

cluster_profile = customers.groupby("segment")[
    [
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share"
    ]
].mean()

cluster_profile.to_csv(REPORTS / "customer_segment_profiles.csv")

joblib.dump(
    {
        "imputer": imputer,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca
    },
    MODELS / "customer_segmentation.joblib"
)

plt.figure(figsize=(8, 6))
plt.scatter(
    customers["pca_1"],
    customers["pca_2"],
    c=customers["segment"],
    alpha=0.6
)
plt.title("Customer Segments - PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.tight_layout()
plt.savefig(REPORTS / "customer_segments_pca.png")
plt.close()

# --------------------------------------------------
# 2. THREE ANOMALY DETECTION METHODS
# --------------------------------------------------

orders = pd.read_csv(DATA / "engineered_orders.csv")
truth = pd.read_csv(DATA / "anomaly_truth.csv")

orders = orders.merge(
    truth.assign(true_anomaly=1),
    on="order_id",
    how="left"
)
orders["true_anomaly"] = orders["true_anomaly"].fillna(0).astype(int)

anomaly_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "order_hour",
    "order_day",
    "day_of_week",
    "order_value_per_item",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
    "rating",
    "avg_prep_min"
]

anomaly_data = orders[anomaly_columns]
anomaly_data = SimpleImputer(strategy="median").fit_transform(anomaly_data)
anomaly_data = StandardScaler().fit_transform(anomaly_data)

contamination = max(
    0.001,
    min(0.5, float(orders["true_anomaly"].mean()))
)

anomaly_models = {
    "Isolation Forest": IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=150
    ),
    "Local Outlier Factor": LocalOutlierFactor(
        n_neighbors=20,
        contamination=contamination
    ),
    "One-Class SVM": OneClassSVM(
        kernel="rbf",
        gamma="scale",
        nu=contamination
    )
}

anomaly_results = []
anomaly_predictions = pd.DataFrame({
    "order_id": orders["order_id"],
    "true_anomaly": orders["true_anomaly"]
})

for name, model in anomaly_models.items():
    predictions = model.fit_predict(anomaly_data)
    predicted_anomaly = (predictions == -1).astype(int)

    if isinstance(model, LocalOutlierFactor):
        scores = -model.negative_outlier_factor_
    else:
        scores = -model.decision_function(anomaly_data)

    anomaly_predictions[name] = predicted_anomaly

    anomaly_results.append({
        "method": name,
        "roc_auc": float(
            roc_auc_score(orders["true_anomaly"], scores)
        ),
        "average_precision": float(
            average_precision_score(orders["true_anomaly"], scores)
        ),
        "detected_anomalies": int(predicted_anomaly.sum())
    })

anomaly_predictions.to_csv(
    DATA / "anomaly_method_predictions.csv",
    index=False
)

pd.DataFrame(anomaly_results).to_csv(
    REPORTS / "anomaly_method_comparison.csv",
    index=False
)

# --------------------------------------------------
# 3. ITEM-BASED RESTAURANT RECOMMENDER
# --------------------------------------------------

interactions = pd.read_csv(DATA / "interactions.csv")

rating_matrix = interactions.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating",
    aggfunc="mean"
)

# Fill missing ratings with zero for item similarity
item_matrix = rating_matrix.fillna(0).T

similarity = cosine_similarity(item_matrix)

similarity_df = pd.DataFrame(
    similarity,
    index=item_matrix.index,
    columns=item_matrix.index
)

recommendations = []

for user_id, ratings in rating_matrix.iterrows():
    rated = ratings.dropna()

    if rated.empty:
        continue

    scores = similarity_df[rated.index].dot(rated.values)
    scores = scores / similarity_df[rated.index].sum(axis=1).replace(0, 1)

    scores = scores.drop(index=rated.index, errors="ignore")
    top_items = scores.sort_values(ascending=False).head(5)

    for restaurant_id, score in top_items.items():
        recommendations.append({
            "user_id": int(user_id),
            "recommended_restaurant_id": int(restaurant_id),
            "recommendation_score": float(score)
        })

recommendations_df = pd.DataFrame(recommendations)

recommendations_df.to_csv(
    DATA / "item_based_recommendations.csv",
    index=False
)

similarity_df.to_csv(
    REPORTS / "restaurant_similarity_matrix.csv"
)

# --------------------------------------------------
# 4. SAVE PART C SUMMARY
# --------------------------------------------------

summary = {
    "customer_segmentation": {
        "customers": int(len(customers)),
        "number_of_segments": 4,
        "pca_explained_variance_ratio": [
            float(x) for x in pca.explained_variance_ratio_
        ],
        "pca_total_explained_variance": float(
            pca.explained_variance_ratio_.sum()
        )
    },
    "anomaly_detection": anomaly_results,
    "recommendation_system": {
        "users": int(rating_matrix.shape[0]),
        "restaurants": int(rating_matrix.shape[1]),
        "interactions": int(len(interactions)),
        "recommendations_generated": int(len(recommendations_df))
    }
}

with open(REPORTS / "customer_intelligence_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nCUSTOMER INTELLIGENCE COMPLETED")
print(json.dumps(summary, indent=4))
print("\nGenerated customer segments, PCA, anomaly comparisons and recommendations.")
