Zomato Order Intelligence

An end-to-end data analytics, machine learning and customer intelligence project designed to analyse food delivery operations, predict delivery times, identify cancellation risks, detect unusual order patterns, segment customers and support customer service workflows.

1. Project Overview

Zomato Order Intelligence is an academic capstone project built using Python, machine learning, PyTorch, Streamlit and FastAPI.

The project uses a synthetically generated Zomato-style dataset to explore food delivery operations, customer behaviour, restaurant interactions, order cancellations, delivery performance and customer support activity.

It combines data engineering, statistical analysis, predictive modelling, customer intelligence, a policy-grounded support assistant and model-serving infrastructure in one reproducible workflow.

Important: The dataset is synthetic and is not sourced from Zomato’s production systems.

2. Project Objectives

* Analyse food delivery orders and customer behaviour.
* Identify factors associated with order cancellations.
* Predict estimated delivery times.
* Detect unusual order activity using multiple anomaly-detection methods.
* Segment customers based on behavioural patterns.
* Generate restaurant recommendations from interaction data.
* Analyse and classify customer support tickets.
* Retrieve relevant help-centre policies for support queries.
* Serve predictions through an API.
* Monitor model size, data integrity, feature drift and descriptive group-level differences.

3. Key Features

Part A — Data Foundation and Statistical Audit

* Deterministic synthetic dataset generation.
* Duplicate removal and data-quality validation.
* Missing-value analysis and imputation.
* Feature engineering.
* Train/test dataset preparation.
* IQR-based outlier flags.
* Statistical summaries and correlation analysis.
* Mann–Whitney U and Chi-square statistical tests.

Part B — Predictive Modelling

Delivery-time prediction

* Scikit-learn regression pipeline.
* Preprocessing and feature transformation.
* Saved model and evaluation metrics.

Cancellation-risk prediction

* Classification model for estimating cancellation risk.
* Classification metrics including precision, recall, F1-score and ROC-AUC.

Neural-network challenger

* PyTorch feed-forward neural network.
* Training and validation workflow.
* Early stopping and saved preprocessing pipeline.
* MPS acceleration on supported Apple Silicon hardware.

Part C — Customer Intelligence

* K-means customer segmentation.
* PCA-based dimensionality reduction.
* Customer segment profiles.
* Isolation Forest anomaly detection.
* Local Outlier Factor anomaly detection.
* One-Class SVM anomaly detection.
* Comparison of anomaly methods against synthetic anomaly labels.
* Item-based restaurant recommendation system.

Part D — Customer Support Assistant

* Support-ticket classification using TF-IDF and Logistic Regression.
* Persistent ChromaDB knowledge-base collection.
* Retrieval from help-centre documents.
* Policy-grounded support responses.
* Weak-retrieval fallback to support contact.
* Guardrails against invented refund promises and unsupported policy details.
* Golden-set evaluation.

The current support assistant uses deterministic retrieval and policy-grounded response logic. It is not a generative LLM-based assistant.

Part E — Model Serving and Responsible AI

* FastAPI prediction service.
* Delivery-time and cancellation-risk endpoints.
* Docker containerisation.
* Model-size validation.
* Train/test data-integrity checks.
* Population Stability Index (PSI) feature-drift monitoring.
* Descriptive city-level cancellation-rate monitoring.
* Automated release checks.

4. Model Performance

Delivery-Time Models

Metric	Scikit-learn ETA Model	PyTorch Neural Challenger
MAE	4.05 minutes	3.64 minutes
RMSE	5.43 minutes	4.84 minutes
R²	0.8642	0.8943

The Scikit-learn model used 9,600 training records and 2,400 testing records.

The neural challenger used 8,132 training records, 1,436 validation records and 2,392 testing records.

These models were evaluated using different splits and therefore the results should not be treated as a controlled head-to-head comparison.

Cancellation Model

The cancellation classifier is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC

The project also includes a separate cancellation prediction endpoint.

Anomaly Detection

The anomaly model achieved:

* ROC-AUC: 1.00
* PR-AUC: 1.00

These results reflect deliberately distinctive anomaly patterns in the synthetic dataset. They should not be interpreted as real-world anomaly-detection performance.

Three anomaly-detection approaches are also compared in the customer intelligence component.

Customer Support Assistant

Evaluation	Result
Ticket triage accuracy	100%
Test tickets	120
Help-centre documents indexed	18
Golden-set questions	16
Retrieval accuracy	62.5%
Grounded-answer rate	87.5%

The ticket classification result is based on synthetic data and should be validated against independently collected real-world tickets before operational use.

5. Customer Intelligence Results

* Customers segmented using K-means into four groups.
* First two PCA components explain approximately 93.87% of variance.
* Anomaly methods evaluated against synthetic anomaly labels.
* Item-based recommendations generated using restaurant interaction data.

Anomaly Method Comparison

Method	ROC-AUC	Average Precision
Isolation Forest	0.9997	0.9814
Local Outlier Factor	0.3402	0.0071
One-Class SVM	0.9633	0.3952

The results show that performance varies substantially by anomaly-detection method.

6. Release Validation

The release-check report verifies:

* All checked model files are below the 25 MB size limit.
* Training and testing order IDs are unique.
* No order IDs overlap between the release-check train and test datasets.
* Six monitored features have PSI values below 0.01.
* City-level predicted cancellation rates are monitored descriptively.

The maximum observed city-level predicted cancellation-rate gap is approximately 0.09.

This difference is a monitoring signal, not evidence of discriminatory behaviour or proof of fairness.

7. Technology Stack

* Python 3.12
* Pandas and NumPy
* Scikit-learn
* PyTorch
* FastAPI
* Streamlit
* ChromaDB
* Joblib
* Matplotlib
* Uvicorn
* Docker
* Git and GitHub
* Unittest

8. Repository Structure

zomato-order-intelligence/
│
├── app/
│   ├── api.py
│   └── dashboard.py
│
├── data/
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── orders.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── cleaned_orders.csv
│   ├── engineered_orders.csv
│   ├── train.csv
│   ├── test.csv
│   └── customer and support outputs
│
├── docs/
│   └── project_architecture.md
│
├── models/
│   ├── delivery_time_model.joblib
│   ├── cancellation_model.joblib
│   ├── anomaly_model.joblib
│   ├── customer_segmentation.joblib
│   ├── ticket_triage_model.joblib
│   ├── neural_network_challenger.pt
│   └── evaluation metrics
│
├── reports/
│   ├── statistical_audit.json
│   ├── model_performance_report.md
│   ├── customer_intelligence_summary.json
│   ├── anomaly_method_comparison.csv
│   ├── rag_golden_set_evaluation.csv
│   ├── support_assistant_metrics.json
│   └── release_checks.json
│
├── src/
│   ├── clean_orders.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── part_a_split_impute.py
│   ├── statistical_audit.py
│   ├── delivery_time_model.py
│   ├── cancellation_model.py
│   ├── anomaly_detection.py
│   ├── neural_network_challenger.py
│   ├── customer_intelligence.py
│   ├── support_analysis.py
│   ├── support_assistant.py
│   └── release_checks.py
│
├── tests/
│   └── test_project.py
│
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md

The ChromaDB persistence directory is generated locally by the support-assistant workflow and is not required to be committed as a binary database.

9. Installation and Setup

Clone the repository:

git clone https://github.com/luvish29/zomato-order-intelligence.git
cd zomato-order-intelligence

Create and activate a virtual environment:

python3 -m venv .venv
source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt

10. Running the Project

Streamlit Dashboard

streamlit run app/dashboard.py

FastAPI Application

uvicorn app.api:app --reload

API documentation is available at:

http://127.0.0.1:8000/docs

Available API Endpoints

Endpoint	                 Purpose
GET /	                         Project status
GET /health	                 Model and service health
POST /predict/eta	         Delivery-time prediction
POST /predict/cancellation	 Cancellation-risk prediction

Both prediction endpoints accept a JSON object containing the required model features.

Docker Deployment

Build the Docker image:

docker build -t zomato-order-intelligence .

Run the container:

docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence

Check service health:

curl http://127.0.0.1:8000/health

11. Running Automated Tests

Run the project tests:

python -m unittest discover -s tests -v

The current automated test suite contains six tests covering:

* Cleaned dataset availability.
* Cleaned dataset record count.
* Engineered dataset availability.
* Anomaly-label count.
* Unique order IDs.
* Trained model availability.

All six tests passed during final validation.

12. Responsible AI and Limitations

* The project uses synthetic rather than live Zomato production data.
* Model performance on synthetic data may differ from real-world performance.
* The anomaly labels contain deliberately generated patterns.
* Customer support classification results may be optimistic because of the synthetic dataset.
* The support assistant relies on retrieved help-centre policies and uses a fallback when retrieval is weak.
* City-level cancellation-rate differences are descriptive monitoring signals and do not establish bias.
* PSI values describe the monitored dataset comparison and do not guarantee future model stability.
* The project does not establish production-grade fairness, privacy or security certification.
* Predictions are intended for academic and analytical demonstration, not automated operational decisions.

13. Future Improvements

* Evaluate models on real-world or independently collected datasets.
* Compare ETA models using an identical split and evaluation protocol.
* Improve cancellation-risk precision and threshold selection.
* Improve retrieval accuracy using a larger and more diverse evaluation set.
* Expand automated API integration tests.
* Strengthen privacy, access control and operational monitoring.
* Introduce continuous model-performance monitoring.

14. Project Status

The project includes data cleaning, statistical auditing, feature engineering, predictive modelling, a neural-network challenger, customer segmentation, anomaly detection, restaurant recommendations, a customer support assistant, a Streamlit dashboard, FastAPI serving, Docker deployment and automated release checks.

The automated test suite passed all six tests during final validation. The project is in its final academic capstone submission stage.

⸻

Project: Zomato Order Intelligence
Repository: https://github.com/luvish29/zomato-order-intelligence
Purpose: Academic Capstone Project