from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import joblib
from pathlib import Path
import numpy as np
from contextlib import asynccontextmanager

# In container, models are copied to /app/models
MODEL_PATH = Path("/app/models/model.joblib")

# Lifespan handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, feature_names
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Please run training script.")
    obj = joblib.load(MODEL_PATH)
    model = obj["model"]
    feature_names = obj.get("feature_names", None)
    print(f"Model loaded with {len(feature_names) if feature_names else '?'} features.")
    yield
    # no teardown required

app = FastAPI(title="BreastCancer Model API", lifespan=lifespan)

class PredictRequest(BaseModel):
    data: List[float]

@app.post("/predict")
def predict(request: PredictRequest):
    x = np.array(request.data, dtype=float)
    if x.ndim != 1:
        raise HTTPException(status_code=400, detail="Input data must be a single list of numbers.")
    try:
        n_features_expected = model.named_steps["scaler"].mean_.shape[0]
    except Exception:
        n_features_expected = None
    if n_features_expected and x.shape[0] != n_features_expected:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {n_features_expected} features, got {x.shape[0]}."
        )
    x = x.reshape(1, -1)
    proba = model.predict_proba(x)[0, 1]
    pred = int(model.predict(x)[0])
    return {"prediction": pred, "probability": float(proba)}
