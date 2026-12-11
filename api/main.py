
"""Order Prediction API — main module.

Provides:
  GET  /              - root
  GET  /health        - health check
  POST /predict       - predict using the default model
  GET  /metrics       - prometheus metrics

Plus sub-routers from:
  api.models     - /models, /predict/model
  api.dataset    - /upload-dataset, /dataset/info
"""

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from . import dataset, models
from .schemas import OrderRequest

# --------------------------------------------------
# Application
# --------------------------------------------------

app = FastAPI(
    title="Order Prediction API",
    description="ML API to predict whether an order will PASS or FAIL",
    version="1.0",
)

Instrumentator().instrument(app).expose(app)

# Total prediction counter
prediction_counter = Counter(
    "order_predictions_total",
    "Total number of order predictions",
    ["result"],
)

# Prediction confidence histograms
pass_probability_histogram = Histogram(
    "order_prediction_pass_probability",
    "Distribution of predicted PASS probabilities",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

fail_probability_histogram = Histogram(
    "order_prediction_fail_probability",
    "Distribution of predicted FAIL probabilities",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

# --------------------------------------------------
# Sub-routers
# --------------------------------------------------

app.include_router(models.router, tags=["Models"])
app.include_router(dataset.router, tags=["Dataset"])

# --------------------------------------------------
# Load the default model
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model_a_random_forest.joblib"

# Allow override via environment variable
if os.environ.get("MODEL_PATH"):
    MODEL_PATH = Path(os.environ["MODEL_PATH"])

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}. "
        f"Run `python src/train.py` first or set MODEL_PATH env var."
    )

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# Root + health
# --------------------------------------------------

@app.get("/")
def root():
    return {"message": "Order Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


# --------------------------------------------------
# Default prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(order: OrderRequest):
    data = order.model_dump()
    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    fail_probability = float(probability[1])
    pass_probability = float(probability[0])

    result = "FAIL" if prediction == 1 else "PASS"

    # Count prediction result
    prediction_counter.labels(result=result).inc()

    # Record prediction confidence
    pass_probability_histogram.observe(pass_probability)
    fail_probability_histogram.observe(fail_probability)

    return {
        "prediction": int(prediction),
        "result": result,
        "pass_probability": round(pass_probability, 4),
        "fail_probability": round(fail_probability, 4),
    }
