# Customer Intelligence Report

## 1. Overview
This report summarises customer segmentation, dimensionality reduction, anomaly detection and restaurant recommendations.

## 2. Customer Segmentation
- Customers analysed: 1,800
- Algorithm: K-means
- Number of clusters: 4
- Customer segment profiles are available in customer_segment_profiles.csv.

## 3. PCA
The first two principal components explain approximately 93.87% of the variance in the data.

## 4. Anomaly Detection Comparison
Three methods were evaluated against the synthetic anomaly labels.

| Method | ROC-AUC | Average Precision |
|---|---:|---:|
| Isolation Forest | 0.9997 | 0.9814 |
| Local Outlier Factor | 0.3402 | 0.0071 |
| One-Class SVM | 0.9633 | 0.3952 |

Isolation Forest performed best on this synthetic evaluation dataset. Local Outlier Factor performed poorly.

## 5. Restaurant Recommendations
An item-based recommendation workflow was built from restaurant interaction data.
- Users represented: 2,996
- Restaurants represented: 80
- Interactions processed: 19,694
- Recommendations generated: 14,980

## 6. Outputs
Key outputs include:
- customer_segments.csv
- anomaly_method_predictions.csv
- item_based_recommendations.csv
- customer_segment_profiles.csv
- anomaly_method_comparison.csv
- restaurant_similarity_matrix.csv
- customer_segments_pca.png

## 7. Limitations
The anomaly labels are synthetic and deliberately generated. These evaluation results do not establish real-world anomaly-detection performance. Customer segments and recommendations also require validation with independently collected data.
