# Zomato Order Intelligence

An end-to-end data science and machine learning project that analyzes Zomato-style food delivery operations using data cleaning, exploratory data analysis, feature engineering, predictive modelling, customer intelligence, recommendation systems, anomaly detection, and customer support automation.

## 1. Project Overview

Zomato Order Intelligence is a data-driven project designed to demonstrate how machine learning and data analytics can support food delivery platforms.

The project uses a synthetic Zomato-style dataset containing information about orders, customers, restaurants, delivery operations, customer interactions, and support tickets.

The system focuses on extracting useful business insights, predicting delivery performance, identifying unusual orders, understanding customer behaviour, generating restaurant recommendations, and assisting with customer support.

**Note:** The dataset is synthetically generated for academic and demonstration purposes. Results should not be interpreted as actual Zomato business performance.

## 2. Project Objectives

- Clean and prepare raw order data for analysis.
- Perform exploratory data analysis (EDA).
- Engineer meaningful features from order information.
- Predict food delivery time.
- Identify potential order anomalies.
- Analyse cancellation behaviour.
- Segment customers based on purchasing patterns.
- Generate restaurant recommendations.
- Classify customer support tickets.
- Build a retrieval-based support assistant.
- Perform automated release validation checks.

## 3. Key Features

### Data Cleaning and Preparation

- Removed duplicate order records.
- Handled invalid data entries.
- Identified and treated missing values.
- Preserved missing-value indicator columns.
- Generated cleaned datasets and cleaning reports.

### Exploratory Data Analysis

- Analysed order patterns and delivery performance.
- Examined relationships between numerical variables.
- Compared delivery times across relevant features.
- Generated statistical summaries and visualisations.

### Feature Engineering

- Extracted order hour, day, month, and day of the week.
- Identified weekend and late-night orders.
- Created meal-period categories.
- Calculated order value per item.
- Integrated customer and restaurant information.

### ETA Prediction

- Built a machine learning pipeline for delivery-time prediction.
- Evaluated model performance using MAE, RMSE, and R².
- Developed a neural network challenger for comparison.

### Cancellation Prediction

- Built a classification model to identify cancellation risk.
- Evaluated performance using accuracy, precision, recall, F1-score, and ROC-AUC.

### Anomaly Detection

- Evaluated multiple anomaly detection techniques.
- Compared predictions against synthetic anomaly labels.

### Customer Intelligence

- Applied K-means clustering to identify customer segments.
- Used PCA for dimensionality reduction.
- Analysed customer purchasing behaviour.
- Generated restaurant recommendations.

### Customer Support Automation

- Classified customer support tickets using TF-IDF and Logistic Regression.
- Implemented document retrieval using a help-centre knowledge base.
- Evaluated retrieval accuracy and grounded-answer performance.

### Release Validation

- Performed automated model and data validation checks.
- Evaluated population stability using PSI.
- Checked API health and model loading.

### API Endpoints

The FastAPI application provides six endpoints:

1. **GET /** – API welcome and basic information.
2. **GET /health** – API health and model-loading status.
3. **POST /predict/eta** – Predict delivery time for an order.
4. **POST /predict/cancellation** – Predict order cancellation probability.
5. **GET /models/status** – Check model loading status and feature counts.
6. **POST /predict/eta/batch** – Predict delivery times for multiple orders in one request.

## 4. Model Performance

### ETA Prediction

- Mean Absolute Error (MAE): 4.05 minutes
- Root Mean Squared Error (RMSE): 5.43 minutes
- R² Score: 0.8642

### Neural Network Challenger

- Mean Absolute Error (MAE): 3.64 minutes
- Root Mean Squared Error (RMSE): 4.84 minutes
- R² Score: 0.8943
- Best Validation Loss: 0.11399

The neural network challenger achieved lower prediction error than the reported ETA baseline. The two results should be interpreted in the context of their respective data splits and evaluation procedures.

### Cancellation Prediction

- Accuracy: 73.67%
- Precision: 15.73%
- Recall: 69.43%
- F1-Score: 25.65%
- ROC-AUC: 0.7869

### Anomaly Detection

Multiple anomaly detection approaches were evaluated:

- Isolation Forest
- Local Outlier Factor
- One-Class SVM

The Isolation Forest model achieved a ROC-AUC of approximately 0.9997 and an average precision of approximately 0.9814 in the customer intelligence evaluation.

Some anomaly evaluation outputs also report perfect scores against synthetic labels. These results should be interpreted cautiously because the anomalies and labels are synthetically generated.

## 5. Customer Intelligence Results

- Customers analysed: 1,800
- Customer segments: 4
- PCA variance explained by the first two components: 93.87%
- Restaurant records: 240
- Customer-restaurant interactions: 19,694
- Recommendations generated: 14,980

K-means clustering was used to identify four customer segments based on purchasing behaviour.

PCA was used to reduce dimensionality and support customer-segment visualisation.

The recommendation system generated restaurant recommendations using customer-restaurant interaction data.

## 6. Customer Support Results

- Total support tickets: 600
- Training records: 480
- Testing records: 120
- Ticket classification accuracy: 100%
- Help-centre documents: 18
- Golden evaluation questions: 16
- Retrieval accuracy: 62.5%
- Grounded-answer rate: 87.5%

The support assistant uses TF-IDF, Logistic Regression, and retrieval from a predefined help-centre knowledge base.

It is a deterministic retrieval-based assistant, not a generative large language model.

The reported classification accuracy is based on a synthetic test dataset and should not be assumed to represent real-world performance.

## 7. Release Validation

Automated release checks were performed to evaluate data and model stability.

### Population Stability Index (PSI)

- Items: 0.002421
- Order Value: 0.002779
- Distance: 0.002912
- Preparation Time: 0.004846
- Rider Load: 0.001517
- Delivery Time: 0.005906

All reported PSI values were below 0.01.

### API Validation

- API health endpoint tested successfully.
- HTTP response: 200.
- ETA model loaded successfully.
- Cancellation model loaded successfully.

### Testing

- Six automated tests passed.
- Python dependency check completed without broken requirements.
- Docker API health check returned HTTP 200.

## 8. Technology Stack

- **Python:** Core programming language.
- **Pandas:** Data manipulation.
- **NumPy:** Numerical computing.
- **Scikit-learn:** Machine learning.
- **Matplotlib:** Data visualisation.
- **Seaborn:** Statistical visualisation.
- **PyTorch:** Neural network challenger.
- **Streamlit:** Interactive dashboard.
- **FastAPI:** API development.
- **ChromaDB:** Document retrieval.
- **Joblib:** Model persistence.
- **Docker:** Containerisation.
- **Git and GitHub:** Version control.

## 9. Repository Structure

The project repository is organised into the following directories:

```text
zomato-order-intelligence/
│
├── app/
│   ├── api.py
│   └── dashboard.py
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── customers.csv
│   ├── restaurants.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   └── processed datasets and outputs
│
├── docs/
│   └── project_architecture.md
│
├── models/
│   └── trained model files
│
├── reports/
│   ├── model_performance_report.md
│   ├── data_quality_report.md
│   ├── customer_intelligence_report.md
│   ├── support_assistant_report.md
│   └── release_validation_report.md
│
├── src/
│   ├── anomaly_detection.py
│   ├── cancellation_model.py
│   ├── clean_orders.py
│   ├── customer_intelligence.py
│   ├── delivery_time_model.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── neural_network_challenger.py
│   ├── part_a_split_impute.py
│   ├── release_checks.py
│   ├── statistical_audit.py
│   ├── support_analysis.py
│   └── support_assistant.py
│
├── tests/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## 10. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- pip

### Clone the Repository

```bash
git clone https://github.com/luvish29/zomato-order-intelligence.git
cd zomato-order-intelligence
```

### Create a Virtual Environment

```bash
python3 -m venv .venv
```

### Activate the Virtual Environment

For macOS/Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 11. Reproducibility and Execution

Run the following scripts from the repository root, in the order shown.

### Step 1: Generate the Dataset

```bash
python data/generate_data.py
```

### Step 2: Clean the Data

```bash
python src/clean_orders.py
```

### Step 3: Perform Exploratory Data Analysis

```bash
python src/eda.py
```

### Step 4: Perform Feature Engineering

```bash
python src/feature_engineering.py
```

### Step 5: Create Train/Test Splits and Imputed Data

```bash
python src/part_a_split_impute.py
```

### Step 6: Perform Statistical Analysis

```bash
python src/statistical_audit.py
```

### Step 7: Train the ETA Prediction Model

```bash
python src/delivery_time_model.py
```

### Step 8: Train the Cancellation Prediction Model

```bash
python src/cancellation_model.py
```

### Step 9: Perform Anomaly Detection

```bash
python src/anomaly_detection.py
```

### Step 10: Train the Neural Network Challenger

```bash
python src/neural_network_challenger.py
```

### Step 11: Perform Customer Intelligence Analysis

```bash
python src/customer_intelligence.py
```

### Step 12: Perform Support Ticket Analysis

```bash
python src/support_analysis.py
```

### Step 13: Run the Support Assistant

```bash
python src/support_assistant.py
```

### Step 14: Run Release Validation

```bash
python src/release_checks.py
```

**Reproducibility note:** The commands above describe the intended execution order based on the scripts' input and output dependencies. A fresh-clone, end-to-end execution of every command in this exact sequence has not been independently verified. Check each script's dependencies and generated outputs when reproducing the project.

## 12. Major Output Summary

- **Data Cleaning:** 11,960 cleaned order records.
- **Feature Engineering:** 11,960 records with 39 columns.
- **Train/Test Split:** 9,568 training records and 2,392 testing records.
- **ETA Prediction:** MAE of approximately 4.05 minutes.
- **Neural Challenger:** MAE of approximately 3.64 minutes.
- **Customer Segmentation:** Four K-means customer segments.
- **PCA:** 93.87% variance explained by the first two components.
- **Anomaly Detection:** Multiple anomaly detection methods evaluated.
- **Recommendation System:** 14,980 recommendations generated.
- **Ticket Classification:** 100% accuracy on the synthetic test split.
- **Support Retrieval:** 62.5% retrieval accuracy.
- **Grounded Answers:** 87.5% grounded-answer rate.
- **Release Validation:** Automated release checks completed.

## 13. Technical Reports

Detailed project findings and validation results are available in the `reports/` directory.

1. `model_performance_report.md`
2. `data_quality_report.md`
3. `customer_intelligence_report.md`
4. `support_assistant_report.md`
5. `release_validation_report.md`

## 14. Verification Caveats and Limitations

- The project uses synthetic data and does not contain actual Zomato operational records.
- Model performance may differ significantly when applied to real-world data.
- Anomaly detection results depend on synthetic anomaly labels.
- Customer segmentation and recommendations are based on generated customer interaction data.
- Ticket classification and support retrieval results are based on a limited synthetic dataset.
- The support assistant uses deterministic retrieval and predefined documents rather than a generative LLM.
- The generator uses a fixed seed of 2026. Some individual modelling scripts use their own random seeds.
- Results depend on the installed package versions and execution environment.
- The documented execution order has not been verified as a complete fresh-clone reproduction.

## 15. Project Status

The project includes:

- Data generation and preprocessing.
- Exploratory data analysis and feature engineering.
- ETA and cancellation prediction models.
- Anomaly detection.
- Neural network challenger.
- Customer segmentation and recommendation system.
- Customer support ticket classification.
- Retrieval-based support assistant.
- Interactive dashboard and API components.
- Automated release validation.
- Technical documentation and reports.

**Repository:** https://github.com/luvish29/zomato-order-intelligence

**Branch:** `main`

---

*Zomato Order Intelligence — A machine learning and data analytics capstone project.*