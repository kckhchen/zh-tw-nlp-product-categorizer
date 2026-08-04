import platform
import sklearn
import joblib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def build_meta(*, version, config, model_info, data, metrics):
    return {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            **config,
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
        },
        "model_info": model_info,
        "data": data,
        "metrics": metrics,
    }


def save_model(model, destination, meta, mapping=None):
    destination.parent.mkdir(parents=True, exist_ok=True)

    package = {"pipeline": model, "meta": meta}
    if mapping:
        package["mapping"] = mapping

    tmp = destination.with_suffix(destination.suffix + ".tmp")
    joblib.dump(package, tmp)
    tmp.replace(destination)

    destination.with_suffix(".report.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    logger.info(
        "Model saved to %s (%.1f KB)", destination, destination.stat().st_size / 1024
    )
