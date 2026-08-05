import hashlib
import logging

import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def load_category_map(path=None):
    if path:
        df = pd.read_csv(path, dtype=str)
        mapping = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
        return mapping
    return None


def drop_small_categories(df, label, min_samples):
    category_counts = df[label].value_counts()
    valid_categories = category_counts[category_counts >= min_samples].index
    dropped = len(category_counts) - len(valid_categories)
    logger.info(
        "min_samples=%d, " + "dropped %d/%d classes",
        min_samples,
        dropped,
        len(category_counts),
    )
    result_df = df[df[label].isin(valid_categories)]

    return result_df, dropped


def _get_base_pipeline(model):
    if isinstance(model, Pipeline):
        return model
    if hasattr(model, "calibrated_classifiers_"):
        return model.calibrated_classifiers_[0].estimator
    raise TypeError(f"unexpected model type: {type(model).__name__}")


def count_features(model, step="tfidf"):
    vec = _get_base_pipeline(model).named_steps[step]
    total = int(vec.transform(["x"]).shape[1])
    if hasattr(vec, "transformer_list"):
        breakdown = {n: len(v.vocabulary_) for n, v in vec.transformer_list}
    else:
        breakdown = {step: len(vec.vocabulary_)}
    return total, breakdown


def file_sha256(path):
    hash = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hash.update(chunk)
    return hash.hexdigest()


def validate_dataframe(df, feature_col, label_col):
    missing = [c for c in (feature_col, label_col) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Column doesn't exist: {missing}. Available cols: {list(df.columns)}"
        )

    n_null = df[feature_col].isna().sum()
    n_blank = (df[feature_col].astype(str).str.strip() == "").sum()
    if n_null or n_blank:
        raise ValueError(
            f"{feature_col} contains {n_null} NaN values, {n_blank} values. Abort."
        )

    if df[label_col].nunique() < 2:
        raise ValueError(
            f"Only {df[label_col].nunique()} categories exist. Cannot train model."
        )
