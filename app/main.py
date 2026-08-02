from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
from typing import List
import joblib
import numpy as np

app = FastAPI(title="Product Classification API")

# loading model
BASE_DIR = Path(__file__).resolve().parent.parent
model_dir = BASE_DIR / "models"
model_path = model_dir / "tfidf_product_prediction.joblib"

model_package = joblib.load(model_path)
pipeline = model_package["pipeline"]
cat_map = model_package["mapping"]
model_meta = model_package["meta"]

classes = pipeline.classes_


class ProductRequest(BaseModel):
    product_name: str = Field(..., min_length=1, max_length=200)


class PredictionItem(BaseModel):
    id: str
    category: str
    probability: float


class PredictResponse(BaseModel):
    product_name: str
    predictions: List[PredictionItem]
    model_version: str


@app.post("/api/v1/predict", response_model=PredictResponse)
def predict_category(request: ProductRequest):
    X_new = [request.product_name]
    probs = pipeline.predict_proba(X_new)[0]
    top3_indices = np.argsort(probs)[-3:][::-1]

    results = []
    for idx in top3_indices:
        cat_id = str(classes[idx])
        results.append(
            {
                "id": cat_id,
                "category": cat_map[cat_id],
                "probability": round(float(probs[idx]), 2),
            }
        )

    return {
        "product_name": request.product_name,
        "predictions": results,
        "model_version": model_meta["version"],
    }
