Zomato Order Intelligence

An end-to-end data analytics and machine learning project designed to analyse food delivery orders, predict delivery times, identify cancellation risks, detect unusual order patterns, and generate customer support insights.

1. Project Overview

Zomato Order Intelligence is a data-driven analytics system built using Python, machine learning, and Streamlit.

The project uses a synthetic Zomato-style dataset to analyse restaurant orders, customer behaviour, delivery performance, cancellations, unusual order activity, and customer support interactions.

The main objective is to transform raw order data into useful insights through data processing, exploratory data analysis, predictive modelling, and interactive visualisation.

2. Project Objectives

* Analyse food delivery order patterns and customer behaviour.
* Identify factors associated with order cancellations.
* Predict estimated delivery times.
* Detect unusual or potentially suspicious order patterns.
* Analyse customer support tickets and customer ratings.
* Monitor operational performance through an interactive dashboard.
* Build a structured and reproducible data analytics workflow.

3. Key Features

Data Processing

* Synthetic dataset generation.
* Data cleaning and duplicate removal.
* Missing-value handling and data-quality checks.
* Feature engineering and dataset preparation.

Machine Learning

* Cancellation prediction model.
* Anomaly detection model.
* Delivery-time prediction model.

Customer Support Analysis

* Support ticket category analysis.
* Customer rating distribution analysis.
* Common support keyword identification.
* Help Centre document analysis.
* Customer support summary and visualisations.

Interactive Dashboard

* Total order and cancellation KPIs.
* Orders by city and meal period.
* Cancellation rate by city and meal period.
* Delivery-time and order-value distributions.
* Anomaly monitoring.
* Individual delivery-time predictions.
* Customer support insights.
* Support ticket category and customer rating charts.
* Recent support ticket preview.
* Order data preview.

Automated Testing

* Dataset existence validation.
* Record-count verification.
* Duplicate order ID checks.
* Anomaly-label validation.
* Trained-model existence checks.

4. Technology Stack

* Python 3.12
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Joblib
* Matplotlib
* Git and GitHub
* Pytest

5. Machine Learning Models

Model	                Purpose	                        Evaluation
Cancellation Model	Predict cancellation risk	Accuracy, Precision, Recall, F1-score, ROC-AUC
Anomaly Detection	Identify unusual orders	        ROC-AUC, PR-AUC
Delivery-Time Model	Estimate delivery duration	MAE, RMSE, R²

Delivery-Time Model Results

* MAE: 4.65 minutes
* RMSE: 5.43 minutes
* R²: 0.8642

The anomaly model achieved ROC-AUC and PR-AUC of 1.00 on the synthetic test dataset. This result reflects the deliberately distinctive anomaly patterns in the generated data and should not be interpreted as real-world performance.

6. Dataset Information

The project uses synthetically generated data with a deterministic random seed.

Main Dataset Files

* restaurants.csv
* customers.csv
* orders.csv
* anomaly_truth.csv
* interactions.csv
* tickets.csv
* help_center.json
* golden_set.json

Processed Datasets

* cleaned_orders.csv
* engineered_orders.csv

The dataset is intended for educational and project demonstration purposes.

7. Project Structure

zomato-order-intelligence/
│
├── data/
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── orders.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── anomaly_truth.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── cleaned_orders.csv
│   └── engineered_orders.csv
│
├── src/
│   ├── clean_orders.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── cancellation_model.py
│   ├── anomaly_detection.py
│   ├── delivery_time_model.py
│   └── support_analysis.py
│
├── app/
│   └── dashboard.py
│
├── models/
│   ├── cancellation_model.joblib
│   ├── anomaly_model.joblib
│   ├── delivery_time_model.joblib
│   └── model metrics JSON files
│
├── reports/
│   ├── charts/
│   ├── eda_summary.txt
│   └── support_analysis_summary.txt
│
├── tests/
│   └── test_project.py
│
├── scripts/
├── experiments/
├── prompts/
├── guardrails/
├── mlops/
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md

8. Installation and Setup

Clone the repository:

git clone https://github.com/luvish29/zomato-order-intelligence.git
cd zomato-order-intelligence

Create a virtual environment:

python3 -m venv .venv

Activate the environment:

source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt

9. Running the Dashboard

Start the Streamlit application:

streamlit run app/dashboard.py

The dashboard will open in your web browser.

10. Running Automated Tests

Run the project validation tests:

python -m pytest -q

The automated tests validate dataset availability, record counts, order ID uniqueness, anomaly labels, and trained model files.

11. Limitations

* The project uses synthetic rather than live Zomato production data.
* Model performance on synthetic data may differ from real-world performance.
* Anomaly detection results depend on the patterns introduced during data generation.
* Predictions are intended for analytical demonstration and not actual operational decision-making.

12. Future Improvements

* Improve model generalisation using real-world datasets.
* Introduce more advanced cancellation-risk analysis.
* Develop API integration for model predictions.
* Enhance dashboard analytics and monitoring.
* Implement model deployment and continuous performance monitoring.
* Improve customer support classification and automated response capabilities.

13. Project Status

Core data processing, exploratory data analysis, feature engineering, three machine learning models, customer support analysis, an interactive Streamlit dashboard, and automated testing have been implemented.

The project is in its final validation and submission preparation phase.

⸻

Project: Zomato Order Intelligence
Repository: https://github.com/luvish29/zomato-order-intelligence
Purpose: Academic Capstone Project