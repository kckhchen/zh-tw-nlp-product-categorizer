import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import sklearn
from fastapi import FastAPI, Response, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, StringConstraints

MODEL_LOADED_AT = datetime.now(timezone.utc).isoformat()
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s - %(levelname)s]  %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Product Classification API")


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        val = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    if not lo <= val <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}, got {val}")
    return val


custom_model_path = os.getenv("MODEL_PATH")
use_example = os.getenv("USE_EXAMPLE_MODEL", "false").lower() == "true"
MAX_STR_LEN = _env_int("MAX_STR_LEN", 300, 1, 10_000)
MAX_BATCH_SIZE = _env_int("MAX_BATCH_SIZE", 100, 1, 10_000)

if custom_model_path and not use_example:
    model_path = Path(custom_model_path)
else:
    model_path = DEFAULT_MODEL_DIR / "example_categorizer.joblib"

if custom_model_path and not use_example and not model_path.exists():
    raise FileNotFoundError(
        f"MODEL_PATH model doesn't exist: {model_path}。"
        f"To use the example model, remove MODEL_PATH or set USE_EXAMPLE_MODEL=true"
    )

if not model_path.exists():
    fallback_path = DEFAULT_MODEL_DIR / "example_categorizer.joblib"
    logger.warning("Warning: Cannot find %s", model_path)
    if fallback_path.exists():
        logger.info("Use fallback example model: %s", fallback_path.name)
        model_path = fallback_path
    else:
        raise FileNotFoundError(
            f"Error: Cannot find fallback example model: {fallback_path}"
        )

model_package = joblib.load(model_path)
pipeline = model_package["pipeline"]
cat_map = model_package.get("mapping", {})
model_meta = model_package["meta"]

classes = pipeline.classes_

ProductName = Annotated[
    str, StringConstraints(min_length=1, max_length=MAX_STR_LEN, strip_whitespace=True)
]


class ProductRequest(BaseModel):
    product_name: ProductName


class PredictionItem(BaseModel):
    id: str
    category: str
    probability: float


class PredictResponse(BaseModel):
    product_name: str
    predictions: list[PredictionItem]
    model_version: str


class BatchResultItem(BaseModel):
    product_name: str
    predictions: list[PredictionItem]


class BatchRequest(BaseModel):
    product_names: Annotated[
        list[ProductName], Field(min_length=1, max_length=MAX_BATCH_SIZE)
    ]


class BatchPredictResponse(BaseModel):
    results: list[BatchResultItem]
    model_version: str


@app.get("/")
async def redirect_to_api():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def liveness():
    return {"status": "ok"}


@app.get("/health/ready", tags=["System"])
def readiness(response: Response):
    checks = {}

    try:
        probs = pipeline.predict_proba(["羅技滑鼠"])[0]
        checks["inference"] = {"ok": True, "n_classes": len(probs)}
    except Exception as e:
        logger.exception("readiness inference check failed")
        checks["inference"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    trained_with = model_meta.get("config", {}).get("sklearn_version")
    checks["sklearn"] = {
        "ok": trained_with == sklearn.__version__,
        "trained": trained_with,
        "running": sklearn.__version__,
    }

    healthy = all(c["ok"] for c in checks.values())
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ready" if healthy else "degraded",
        "model_version": model_meta.get("version"),
        "loaded_at": MODEL_LOADED_AT,
        "checks": checks,
    }


@app.get("/api/v1/model/info", tags=["System"])
def get_model_info():
    return {"status": "active", "model_metadata": model_meta}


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
                "category": cat_map.get(cat_id, "UNKNOWN"),
                "probability": float(probs[idx]),
            }
        )

    return {
        "product_name": request.product_name,
        "predictions": results,
        "model_version": model_meta["version"],
    }


@app.post("/api/v1/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchRequest):
    probs = pipeline.predict_proba(req.product_names)
    top3_indices = np.argsort(probs, axis=1)[:, -3:][:, ::-1]

    batch_results = []
    for i, name in enumerate(req.product_names):
        item_predictions = []
        for j in top3_indices[i]:
            cat_id = str(classes[j])
            item_predictions.append(
                {
                    "id": cat_id,
                    "category": cat_map.get(cat_id, "UNKNOWN"),
                    "probability": float(probs[i, j]),
                }
            )

        batch_results.append({"product_name": name, "predictions": item_predictions})

    return {"results": batch_results, "model_version": model_meta["version"]}
