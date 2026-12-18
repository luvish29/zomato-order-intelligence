# Zomato Order Intelligence — Project Architecture

## 1. Architecture Overview

The project follows a structured data analytics and machine learning workflow.

```mermaid
flowchart TD
    A["Synthetic Dataset Generation"] --> B["Raw Data Files"]
    B --> C["Data Cleaning"]
    C --> D["Feature Engineering"]
    D --> E["Prepared Order Dataset"]

    E --> F["Cancellation Prediction Model"]
    E --> G["Anomaly Detection Model"]
    E --> H["Delivery Time Prediction Model"]

    F --> I["Trained Models"]
    G --> I
    H --> I

    I --> J["Streamlit Dashboard"]
    E --> J

    J --> K["Order Analytics"]
    J --> L["Cancellation Analysis"]
    J --> M["Anomaly Monitoring"]
    J --> N["Delivery Time Prediction"]

    O["Automated Tests"] --> P["Project Validation"]
    I --> P
cat docs/project_architecture.md
