
from pathlib import Path

import pandas as pd
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "engineered_orders.csv"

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

# Convert important columns safely
for col in ["order_value_inr", "delivery_time_min", "cancelled", "is_anomaly"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Sidebar filters
st.sidebar.header("Filters")

if "city" in df.columns:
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

st.subheader("Order Data Preview")
st.dataframe(df.head(100), use_container_width=True)

st.caption("Zomato Order Intelligence | Capstone Project")
