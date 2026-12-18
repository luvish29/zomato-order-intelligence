# Model Performance Report
## Zomato Order Intelligence

### 1. Introduction
This report evaluates the machine learning models developed for the Zomato Order Intelligence project. The models focus on order cancellation prediction, unusual order detection, and delivery-time estimation.

The models were trained and evaluated using the project's synthetic dataset.

### 2. Cancellation Prediction Model

The cancellation prediction model identifies orders that may be cancelled.

| Metric | Result |
|---|---:|
| Accuracy | 73.67% |
| Precision | 15.73% |
| Recall | 69.43% |
| F1-score | 25.65% |
| ROC-AUC | 78.69% |

The model identifies a substantial proportion of cancelled orders, as reflected by its recall. However, its relatively low precision indicates that many predicted cancellations are not actual cancellations. This is an important area for future improvement.

### 3. Anomaly Detection Model

The anomaly detection model identifies unusual order patterns.

| Metric | Result |
|---|---:|
| ROC-AUC | 100% |
| PR-AUC | 100% |
| Training records | 9,600 |
| Testing records | 2,400 |
| Anomaly records in dataset | 120 |

The model achieved perfect evaluation scores on the synthetic test dataset. The dataset contains deliberately generated extreme order patterns, which makes these anomalies easier to distinguish.

These results should not be interpreted as guaranteed performance on real-world orders.

### 4. Delivery-Time Prediction Model

The delivery-time prediction model estimates how long an order may take to be delivered.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 4.05 minutes |
| Root Mean Squared Error (RMSE) | 5.43 minutes |
| R-squared (R²) | 0.8642 |
| Training records | 9,600 |
| Testing records | 2,400 |

The model achieved an R-squared score of approximately 86.42%. Its mean absolute error indicates that its predictions differed from actual delivery times by approximately 4.05 minutes on average on the test dataset.

### 5. Overall Observations

- The cancellation model provides useful risk identification but requires precision improvements.
- The anomaly model successfully identifies the deliberately generated unusual order patterns.
- The delivery-time model demonstrates good predictive performance on the test dataset.
- The results are based on synthetic data and require validation using real-world data before operational use.

### 6. Limitations

1. The dataset is synthetically generated and may not fully represent real customer behaviour.
2. The anomaly detection results are influenced by the deliberately distinctive patterns used to generate anomalies.
3. The cancellation model produces false-positive predictions.
4. Model performance may change when applied to real-world restaurant and delivery data.

### 7. Conclusion

The project successfully developed three machine learning models for cancellation prediction, anomaly detection, and delivery-time estimation.

The results demonstrate the potential of data analytics and machine learning in understanding food delivery operations. Further improvements and validation with real-world data would strengthen the system.
