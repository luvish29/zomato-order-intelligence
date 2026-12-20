from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
import logging
import time
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

(BASE_DIR / "reports").mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("zomato_api")
logger.setLevel(logging.INFO)

if not logger.handlers:
    file_handler = logging.FileHandler(
        BASE_DIR / "reports" / "api_requests.log"
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    logger.addHandler(file_handler)

logger.propagate = False

app = FastAPI(
    title="Zomato Order Intelligence API",
    description="ETA prediction and cancellation risk API",
    version="1.0.0"
)

try:
    eta_model = joblib.load(MODEL_DIR / "delivery_time_model.joblib")
    cancellation_model = joblib.load(MODEL_DIR / "cancellation_model.joblib")
    eta_features = list(eta_model.feature_names_in_)
except Exception as exc:
    raise RuntimeError(f"Could not load prediction models: {exc}")

cancellation_features = [
    "items", "order_value_inr", "distance_km", "prep_time_min",
    "rider_load", "promo_used", "order_hour", "day_of_week",
    "is_weekend", "is_late_night", "monthly_orders",
    "avg_order_value_inr", "promo_share", "late_night_share",
    "avg_prep_min", "rating", "city_x", "weather",
    "payment_mode", "meal_period", "cuisine", "price_tier"
]


class PredictionInput(BaseModel):
    features: dict = Field(
        ...,
        description="Feature names and values required by the prediction model"
    )
class BatchPredictionInput(BaseModel):
    orders: list[PredictionInput] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of orders for batch ETA prediction"
    )


@app.middleware("http")
async def request_logging(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = round((time.time() - start) * 1000, 2)

    print(
        f"API_REQUEST method={request.method} "
        f"path={request.url.path} "
        f"status={response.status_code} "
        f"duration_ms={duration}",
        flush=True
    )

    return response


@app.get("/")
def root():
    return {
        "project": "Zomato Order Intelligence",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "eta_model_loaded": True,
        "cancellation_model_loaded": True
    }


@app.post("/predict/eta")
def predict_eta(request: PredictionInput):
    try:
        missing = [f for f in eta_features if f not in request.features]
        if missing:
            raise HTTPException(
                status_code=422,
                detail={"missing_features": missing}
            )

        data = pd.DataFrame(
            [{f: request.features[f] for f in eta_features}]
        )
        prediction = float(eta_model.predict(data)[0])

        return {
            "predicted_delivery_time_minutes": round(prediction, 2)
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict/cancellation")
def predict_cancellation(request: PredictionInput):
    try:
        missing = [
            f for f in cancellation_features
            if f not in request.features
        ]
        if missing:
            raise HTTPException(
                status_code=422,
                detail={"missing_features": missing}
            )

        data = pd.DataFrame([{
            f: request.features[f] for f in cancellation_features
        }])

        probability = float(
            cancellation_model.predict_proba(data)[0][1]
        )
        prediction = int(cancellation_model.predict(data)[0])

        return {
            "cancellation_prediction": prediction,
            "cancellation_probability": round(probability, 4)
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/models/status")
def models_status():
    return {
        "eta_model": {
            "loaded": eta_model is not None,
            "feature_count": len(eta_features)
        },
        "cancellation_model": {
            "loaded": cancellation_model is not None,
            "feature_count": len(cancellation_features)
        }
    }


@app.post("/predict/eta/batch")
def predict_eta_batch(request: BatchPredictionInput):
    try:
        rows = []

        for index, order in enumerate(request.orders):
            missing = [
                feature for feature in eta_features
                if feature not in order.features
            ]

            if missing:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "order_index": index,
                        "missing_features": missing
                    }
                )

            rows.append({
                feature: order.features[feature]
                for feature in eta_features
            })

        data = pd.DataFrame(rows)
        predictions = eta_model.predict(data)

        return {
            "total_orders": len(request.orders),
            "predictions": [
                {
                    "order_index": index,
                    "predicted_delivery_time_minutes": round(
                        float(prediction), 2
                    )
                }
                for index, prediction in enumerate(predictions)
            ]
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
