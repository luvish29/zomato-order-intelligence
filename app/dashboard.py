
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "engineered_orders.csv"
DELIVERY_MODEL_PATH = BASE_DIR / "models" / "delivery_time_model.joblib"

st.set_page_config(
    page_title="Zomato Order Intelligence",
    page_icon="🍽️",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

st.title("Zomato Order Intelligence")
st.caption("Order analytics, cancellation trends and anomaly monitoring")

if not DATA_PATH.exists():
    st.error("Engineered dataset not found. Run the feature engineering script first.")
    st.stop()

df = load_data()

# Standardize city column name
if "city" not in df.columns and "city_x" in df.columns:
    df = df.rename(columns={"city_x": "city"})

# Convert important columns safely
for col in ["order_value_inr", "delivery_time_min", "cancelled", "is_anomaly"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Sidebar filters
st.sidebar.header("Filters")

city_column = "city" if "city" in df.columns else "city_x"

if city_column in df.columns:
    cities = sorted(df["city"].dropna().astype(str).unique())
    selected_cities = st.sidebar.multiselect(
        "Select city",
        cities,
        default=cities
    )
    df = df[df["city"].astype(str).isin(selected_cities)]

if "meal_period" in df.columns:
    periods = sorted(df["meal_period"].dropna().astype(str).unique())
    selected_periods = st.sidebar.multiselect(
        "Meal period",
        periods,
        default=periods
    )
    df = df[df["meal_period"].astype(str).isin(selected_periods)]

# Main metrics
total_orders = len(df)

cancellation_rate = (
    df["cancelled"].mean() * 100
    if "cancelled" in df.columns and total_orders else 0
)

average_delivery = (
    df["delivery_time_min"].mean()
    if "delivery_time_min" in df.columns else 0
)

anomaly_count = (
    int(df["is_anomaly"].fillna(0).sum())
    if "is_anomaly" in df.columns else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", f"{total_orders:,}")
col2.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")
col3.metric("Avg Delivery Time", f"{average_delivery:.1f} min")
col4.metric("Anomaly Records", f"{anomaly_count:,}")

st.divider()

# City analysis
if "city" in df.columns:
    st.subheader("Orders by City")
    st.bar_chart(df["city"].value_counts())

# Meal period analysis
if "meal_period" in df.columns:
    st.subheader("Orders by Meal Period")
    st.bar_chart(df["meal_period"].value_counts())

# Cancellation Analysis
if "cancelled" in df.columns:
    st.divider()
    st.header("Cancellation Analysis")

    col1, col2 = st.columns(2)

    # Cancellation rate by city
    if "city" in df.columns:
        with col1:
            st.subheader("Cancellation Rate by City")

            city_cancellations = (
                df.groupby(city_column)["cancelled"]
                .mean()
                .mul(100)
                .sort_values(ascending=False)
            )

            st.bar_chart(city_cancellations)

    # Cancellation rate by meal period
    if "meal_period" in df.columns:
        with col2:
            st.subheader("Cancellation Rate by Meal Period")

            meal_cancellations = (
                df.groupby("meal_period")["cancelled"]
                .mean()
                .mul(100)
                .sort_values(ascending=False)
            )

            st.bar_chart(meal_cancellations)

# Delivery time analysis
if "delivery_time_min" in df.columns:
    st.subheader("Delivery Time Distribution")
    delivery_data = df["delivery_time_min"].dropna()
    if not delivery_data.empty:
        st.bar_chart(
            delivery_data.value_counts().sort_index().head(30)
        )

# Order value analysis
if "order_value_inr" in df.columns:
    st.subheader("Order Value Distribution")
    order_values = df["order_value_inr"].dropna()
    if not order_values.empty:
        st.bar_chart(
            order_values.value_counts().sort_index().head(30)
        )

# Anomaly records
if "is_anomaly" in df.columns:
    st.subheader("Anomaly Monitoring")
    anomalies = df[df["is_anomaly"] == 1]
    st.write(f"Anomaly records in selected data: {len(anomalies):,}")
    if not anomalies.empty:
        st.dataframe(anomalies.head(100), use_container_width=True)
# Delivery Time Prediction
st.divider()
st.subheader("Delivery Time Prediction")

if DELIVERY_MODEL_PATH.exists():
    delivery_model = joblib.load(DELIVERY_MODEL_PATH)

    if "order_id" in df.columns:
        order_ids = df["order_id"].dropna().unique().tolist()

        if order_ids:
            selected_order = st.selectbox(
                "Select an order",
                order_ids,
                key="delivery_prediction_order"
            )

            order_row = df[df["order_id"] == selected_order].iloc[[0]]

            feature_columns = list(delivery_model.feature_names_in_)
            prediction_input = order_row.reindex(
                columns=feature_columns
            )

            if prediction_input.isnull().all(axis=1).iloc[0]:
                st.warning("No usable features available for this order.")
            else:
                predicted_time = delivery_model.predict(
                    prediction_input
                )[0]

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted Delivery Time",
                    f"{predicted_time:.1f} min"
                )

                if "delivery_time_min" in order_row.columns:
                    actual_time = order_row["delivery_time_min"].iloc[0]
                    col2.metric(
                        "Actual Delivery Time",
                        f"{actual_time:.1f} min"
                    )
else:
    st.warning("Delivery-time model not found.")
# Customer Support Insights
st.divider()
st.header("Customer Support Insights")

TICKETS_PATH = BASE_DIR / "data" / "tickets.csv"
INTERACTIONS_PATH = BASE_DIR / "data" / "interactions.csv"
HELP_CENTER_PATH = BASE_DIR / "data" / "help_center.json"

if TICKETS_PATH.exists() and INTERACTIONS_PATH.exists() and HELP_CENTER_PATH.exists():

    tickets_df = pd.read_csv(TICKETS_PATH)
    interactions_df = pd.read_csv(INTERACTIONS_PATH)

    import json

    with open(HELP_CENTER_PATH, "r", encoding="utf-8") as file:
        help_docs = json.load(file)

    support_col1, support_col2, support_col3 = st.columns(3)

    support_col1.metric("Total Support Tickets", f"{len(tickets_df):,}")
    support_col2.metric(
        "Average Customer Rating",
        f"{interactions_df['rating'].mean():.2f}/5"
    )
    support_col3.metric("Help Centre Documents", len(help_docs))

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Support Tickets by Category")
        category_counts = tickets_df["category"].value_counts()
        st.bar_chart(category_counts)

    with col2:
        st.subheader("Customer Rating Distribution")
        rating_counts = interactions_df["rating"].value_counts().sort_index()
        st.bar_chart(rating_counts)

    st.subheader("Recent Support Tickets")
    st.dataframe(tickets_df.head(20), use_container_width=True)

else:
    st.warning("Customer support data files are missing.")
st.subheader("Order Data Preview")
st.dataframe(df.head(100), use_container_width=True)

st.caption("Zomato Order Intelligence | Capstone Project")
