# Release Validation Report

## 1. Overview
This report summarises the automated release checks for the Zomato Order Intelligence project.

## 2. Model Size Validation
All checked model files were below the required 25 MB limit.
- Delivery-time model: approximately 20.4 MB
- Other checked model files: below 1 MB each, except the neural challenger and its preprocessor, which are substantially smaller than the limit.

## 3. Dataset Integrity
- Training records: 9,568
- Testing records: 2,392
- Training order IDs unique: Yes
- Testing order IDs unique: Yes
- Train/test ID overlap: 0

## 4. Feature Drift Monitoring
Population Stability Index values from the release-check report:

| Feature | PSI |
|---|---:|
| Items | 0.002421 |
| Order value | 0.002779 |
| Distance | 0.002912 |
| Preparation time | 0.004846 |
| Rider load | 0.001517 |
| Delivery time | 0.005906 |

All six monitored PSI values were below 0.01 in this comparison.

## 5. Descriptive Group Monitoring
Predicted cancellation rates were monitored by city. The maximum observed difference between city-level rates was approximately 0.09.

This is a descriptive monitoring signal, not proof of discrimination or fairness.

## 6. API and Deployment Validation
The FastAPI service was run in Docker. The health endpoint returned HTTP 200 and reported that both the ETA and cancellation models were loaded.

## 7. Automated Tests
The project test suite completed successfully:
- Six tests executed
- Six tests passed

## 8. Limitations
These checks are limited to the available synthetic datasets and current project implementation. They do not establish production-grade fairness, privacy, security or future model stability.
