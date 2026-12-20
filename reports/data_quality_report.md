# Data Quality and Statistical Audit Report

## 1. Overview
This report documents the data-cleaning and statistical-audit workflow for the Zomato Order Intelligence capstone.

The project uses a deterministic synthetic food-delivery dataset.

## 2. Cleaning Results
- Original order records: 12,400
- Exact duplicate rows removed: 400
- Additional invalid rows removed: 40
- Final cleaned order records: 11,960
- Remaining duplicate order IDs: 0
- Synthetic anomaly-labelled records retained: 120

## 3. Data Quality Rules
- Rows with non-positive item counts were removed.
- Rows with negative delivery distances were removed.
- Invalid numeric values were handled as missing values.
- Zero rider load was retained as a valid value.
- Missing numeric values were imputed using statistics fitted on the training data.

## 4. Missing Values
The cleaned dataset contained missing values in:
- Distance: 479
- Preparation time: 360
- Rider load: 359
- Weather: 239

## 5. Dataset Preparation
The cleaned data was divided into training and testing datasets using random state 42.
- Training records: 9,568
- Testing records: 2,392
- Train/test order ID overlap: 0

Imputation was fitted on training data and then applied to the test data.

## 6. Statistical Audit
The audit includes:
- Descriptive statistical summaries
- Pearson correlation analysis
- Mann–Whitney U testing
- Chi-square testing
- IQR-based outlier flags

The observed Pearson correlation between distance and delivery time was approximately 0.7989.

## 7. Limitations
The dataset is synthetic. Statistical relationships and data-quality results should not be treated as evidence about actual Zomato operations.
