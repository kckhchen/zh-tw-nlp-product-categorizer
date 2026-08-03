import pandas as pd
import logging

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
