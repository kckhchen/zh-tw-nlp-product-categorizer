import os
import joblib
import pandas as pd
import argparse
import math
import json
import platform
from datetime import datetime, timezone
import sklearn
import logging
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.base import clone

EX_DATA_PATH = "data/example_training_data.csv"
EX_CAT_MAP_PATH = "data/example_cat_map.csv"
EX_OUTPUT = "models/example_categorizer.joblib"
EX_X = "product_name"
EX_Y = "cat_id"


logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s - %(levelname)s]  %(message)s"
)
logger = logging.getLogger(__name__)


def _validate_args(parser, args):
    conditional_args = ["data", "X", "y", "output"]

    if args.use_example:
        provided_forbidden_args = [
            arg for arg in conditional_args if getattr(args, arg) is not None
        ]
        if provided_forbidden_args:
            flags = ", ".join([f"--{arg}" for arg in provided_forbidden_args])
            parser.error(f"flag --use-example cannot be used with : {flags}")
    else:
        missing_args = [arg for arg in conditional_args if getattr(args, arg) is None]
        if missing_args:
            flags = ", ".join([f"--{arg}" for arg in missing_args])
            parser.error(
                f"These flags are required unless --use-example is present: {flags}"
            )


def _resolve_n_jobs(requested):
    if requested is not None and requested != -1:
        return requested
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, available - 1)


def _resolve_min_samples(cv, cv_cal, test_size):
    required = math.ceil(max(cv, cv_cal) / (1 - test_size))
    if args.min_samples is None:
        min_samples = required
        min_samples_source = "auto"
    else:
        if args.min_samples < required:
            raise ValueError(
                f"--min_samples={args.min_samples} too low:"
                f"cv={cv}, calibration_cv={cv_cal}, test_size={test_size} "
                f"At least {required} data points per category required."
            )
        min_samples = args.min_samples
        min_samples_source = "explicit"

    return min_samples, min_samples_source


def _check_paths(data_path, map_path, destination):
    out = {}
    if not Path(data_path).exists():
        raise FileNotFoundError(f"--data does not exist: {data_path}")

    if map_path and not Path(map_path).exists():
        raise FileNotFoundError(f"--map does not exist: {map_path}")

    if Path(destination).exists():
        logger.warning(
            "Current output path exists: %s. Existing model will be overwritten.",
            destination,
        )


def _resolve_args(args):
    if args.use_example:
        data_path = EX_DATA_PATH
        map_path = EX_CAT_MAP_PATH
        destination = EX_OUTPUT
        feature = EX_X
        label = EX_Y
    else:
        data_path = args.data
        map_path = args.map
        destination = args.output
        feature = args.X
        label = args.y

    _check_paths(data_path, map_path, destination)
    min_samples, min_samples_source = _resolve_min_samples(
        args.cv, args.cv_cal, args.test_size
    )
    n_jobs = _resolve_n_jobs(args.n_jobs)

    return (
        data_path,
        map_path,
        destination,
        {
            "cv": args.cv,
            "calibration_cv": args.cv_cal,
            "test_size": args.test_size,
            "random_state": args.random_state,
            "n_jobs": n_jobs,
            "min_samples": min_samples,
            "min_samples_source": min_samples_source,
            "feature_col": feature,
            "label_col": label,
        },
    )


def _load_training_data(path):
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError as e:
        logger.error(f"Traininig data not found: {path}")
        raise
    except Exception as e:
        logger.error(f"Unexpected Error: {e}")
        raise


def _load_category_map(path=None):
    if path:
        df = pd.read_csv(path, dtype=str)
        mapping = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
        return mapping
    return None


def _drop_small_categories(df, label, min_samples, cv, cv_cal, test_size):
    required = math.ceil(max(cv, cv_cal) / (1 - test_size))
    min_samples = min_samples if min_samples is not None else required

    category_counts = df[label].value_counts()
    valid_categories = category_counts[category_counts >= min_samples].index
    dropped = len(category_counts) - len(valid_categories)
    logger.info(
        f"min_samples={min_samples} (auto={args.min_samples is None}), "
        f"dropped {dropped}/{len(category_counts)} classes"
    )
    result_df = df[df[label].isin(valid_categories)]

    return result_df, dropped


def _train_mnb_grid(X_train, y_train, vectorizer, cv, n_jobs):

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    mnb_pipeline = Pipeline(
        [
            ("tfidf", vectorizer),
            ("clf", MultinomialNB()),
        ]
    )
    mnb_param_grid = {
        "clf__alpha": [0.1, 0.5, 1.0],
        "clf__fit_prior": [True, False],
        "tfidf__char__ngram_range": [(1, 3), (2, 4)],
        "tfidf__char__min_df": [1, 3],
        "tfidf__char__analyzer": ["char", "char_wb"],
    }
    mnb_grid = GridSearchCV(
        estimator=mnb_pipeline,
        param_grid=mnb_param_grid,
        cv=cv,
        n_jobs=-n_jobs,
        scoring="f1_macro",
    )
    mnb_grid.fit(X_train, y_train, clf__sample_weight=sample_weight)

    return mnb_grid


def _train_svc_grid(X_train, y_train, vectorizer, random_state, cv, n_jobs):
    svc_pipeline = Pipeline(
        [
            ("tfidf", vectorizer),
            ("clf", LinearSVC(class_weight="balanced", random_state=random_state)),
        ]
    )
    svc_param_grid = {
        "clf__C": [0.1, 1.0, 10.0],
        "tfidf__char__ngram_range": [(1, 3), (2, 4)],
        "tfidf__char__min_df": [1, 3],
        "tfidf__char__analyzer": ["char", "char_wb"],
    }
    svc_grid = GridSearchCV(
        estimator=svc_pipeline,
        param_grid=svc_param_grid,
        cv=cv,
        n_jobs=n_jobs,
        scoring="f1_macro",
    )
    svc_grid.fit(X_train, y_train)

    return svc_grid


def _build_mnb(mnb_grid):
    return clone(mnb_grid.best_estimator_), mnb_grid.best_params_


def _build_svc(svc_grid, cv_cal):
    base = clone(svc_grid.best_estimator_)
    return (
        CalibratedClassifierCV(estimator=base, cv=cv_cal, n_jobs=1, ensemble=False),
        svc_grid.best_params_,
    )


def _cv_score(est, kind, X, y, cv):
    if kind == "mnb":
        sample_weight = compute_sample_weight("balanced", y)
        return cross_val_score(
            est,
            X,
            y,
            cv=cv,
            scoring="f1_macro",
            params={"clf__sample_weight": sample_weight},
        ).mean()
    return cross_val_score(est, X, y, cv=cv, scoring="f1_macro").mean()


def _fit(est, kind, X, y):
    if kind == "mnb":
        sw = compute_sample_weight(class_weight="balanced", y=y)
        return est.fit(X, y, clf__sample_weight=sw)
    return est.fit(X, y)


def _build_meta(*, version, config, model_info, data, metrics):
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


def _save_model(model, destination, meta, mapping=None):

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)

    package = {"pipeline": model, "meta": meta}
    if mapping:
        package["mapping"] = mapping

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    joblib.dump(package, tmp)
    tmp.replace(dest)

    dest.with_suffix(".report.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    logger.info(f"Model saved to {dest} ({dest.stat().st_size / 1024:.1f} KB)")


def _print_classification_report(model, X_test, y_test, mapping=None):

    y_pred = model.predict(X_test)
    labels = sorted(y_test.unique())
    if mapping:
        target_names = [
            f"{label} - {mapping.get(str(label), 'unknown')}" for label in labels
        ]
    else:
        target_names = None
    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )

    pd.set_option("display.unicode.east_asian_width", True)
    df_report = pd.DataFrame(report).T.round(4)
    logger.info("Classification Report: \n\n" + df_report.to_string() + "\n")

    return report


def train_model(args):

    data_path, map_path, destination, config = _resolve_args(args)
    logger.info(
        "Paths and configs:\n\n"
        + "Training Data: %s\n"
        + "Model Destination: %s\n"
        + "Mapping: %s\n"
        + "Config:: %s\n",
        data_path,
        destination,
        map_path,
        json.dumps(config, indent=2),
    )

    df_raw = _load_training_data(data_path)
    random_state = config["random_state"]
    test_size = config["test_size"]
    min_samples = config["min_samples"]
    cv = config["cv"]
    cv_cal = config["calibration_cv"]
    n_jobs = config["n_jobs"]
    feature_col = config["feature_col"]
    label_col = config["label_col"]

    mapping = _load_category_map(map_path)

    df, dropped = _drop_small_categories(
        df_raw, label_col, min_samples, cv, cv_cal, test_size
    )
    X = df[feature_col]
    y = df[label_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    tfidf = FeatureUnion(
        [
            ("char", TfidfVectorizer(sublinear_tf=True)),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"[A-Za-z0-9]+",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    logger.info("Start training MNB/SVC models...")
    mnb_grid = _train_mnb_grid(X_train, y_train, tfidf, cv, n_jobs)
    svc_grid = _train_svc_grid(X_train, y_train, tfidf, random_state, cv, n_jobs)

    logger.info("Training completed. Picking best model...")
    mnb_est, mnb_params = _build_mnb(mnb_grid)
    svc_est, svc_params = _build_svc(svc_grid, cv_cal)

    mnb_score = mnb_grid.best_score_
    svc_score = _cv_score(clone(svc_est), "svc", X_train, y_train, cv)

    est, kind, params, sel_score = (
        (svc_est, "svc", svc_params, svc_score)
        if svc_score >= mnb_score
        else (mnb_est, "mnb", mnb_params, mnb_score)
    )

    # train eval model for score reporting
    eval_model = _fit(clone(est), kind, X_train, y_train)
    report = _print_classification_report(eval_model, X_test, y_test, mapping=mapping)

    # train final model with all data
    logger.info("Fitting final model...")
    final_model = _fit(clone(est), kind, X, y)

    # without held-out set, final model sanity check
    assert list(final_model.classes_) == sorted(
        y.unique().astype(type(final_model.classes_[0]))
    ), "final model category mismatch"

    train_f1 = f1_score(y, final_model.predict(X), average="macro")
    eval_train_f1 = f1_score(y_train, eval_model.predict(X_train), average="macro")
    logger.info(
        f"Sanity — final train f1: {train_f1:.4f} | eval train f1: {eval_train_f1:.4f}"
    )
    if train_f1 < eval_train_f1 - 0.05:
        raise RuntimeError(
            f"final refit anomaly: {train_f1:.4f} vs {eval_train_f1:.4f}"
        )

    meta = _build_meta(
        version=args.version,
        config=config,
        model_info={
            "kind": kind,
            "model_params": params,
        },
        data={
            "source": os.path.basename(data_path),
            "n_total": len(df_raw),
            "n_train_eval": len(X_train),
            "n_train_final": len(X),
            "n_test": len(X_test),
            "n_classes": int(y.nunique()),
            "dropped_classes": dropped,
        },
        metrics={
            "selection_f1_macro": sel_score,
            "test_f1_macro": report["macro avg"]["f1-score"],
            "test_accuracy": report["accuracy"],
            "train_f1_macro": train_f1,
        },
    )

    _save_model(
        final_model,
        destination,
        meta,
        mapping=_load_category_map(args.map) if args.map else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E-commerce NLP Categorizer Trainer")

    parser.add_argument("--data", type=str, help="Path to training data (csv)")
    parser.add_argument("--X", type=str, help="Feature column for training")
    parser.add_argument("--y", type=str, help="Label column for training")
    parser.add_argument("--map", type=str, help="Path to mapping csv")
    parser.add_argument("--output", type=str, help="Path to store the trained model")

    parser.add_argument(
        "--use-example",
        action="store_true",
        help="Use example data to train model",
    )

    parser.add_argument("--random-state", type=int, default=100, help="Random state")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size")
    parser.add_argument(
        "-v", "--version", type=str, default="", help="Set version name"
    )
    parser.add_argument(
        "--cv", type=int, default=5, help="Folds for hyperparameter grid search"
    )
    parser.add_argument(
        "--cv-cal",
        type=int,
        default=3,
        help="Folds for probability calibration (sigmoid needs few)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="Drop classes below this count (auto-derived if omitted)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Parallel jobs (default: auto, cpu_affinity-1). "
        "Use 1 for deterministic timing, -1 for auto.",
    )

    args = parser.parse_args()

    _validate_args(parser, args)

    train_model(args)
