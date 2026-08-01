from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import joblib
import numpy as np

app = FastAPI(title="Product Classification API")

# loading model
BASE_DIR = Path(__file__).resolve().parent.parent
model_dir = BASE_DIR / "models"
model_path = model_dir / "tfidf_product_prediction.joblib"

model_package = joblib.load(model_path)
model = model_package["pipeline"]
mapping = model_package["mapping"]

classes = model.classes_


class ProductRequest(BaseModel):
    product_name: str


@app.post("/api/v1/predict")
def predict_category(request: ProductRequest):
    X_new = [request.product_name]
    probs = model.predict_proba(X_new)[0]
    top3_indices = np.argsort(probs)[-3:][::-1]
    results = []
    for idx in top3_indices:
        cat_id = str(classes[idx])
        results.append(
            {
                "id": cat_id,
                "category": mapping[cat_id],
                "probability": round(float(probs[idx]), 2),
            }
        )

    return {"product_name": request.product_name, "predictions": results}
