import pandas as pd
import json
import logging
from pathlib import Path
from joblib import effective_n_jobs
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split, cross_val_score, ParameterGrid
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.base import clone

from helpers.config import get_resolved_args
from helpers.data import (
    load_category_map,
    drop_small_categories,
    count_features,
    file_sha256,
    validate_dataframe,
)
from helpers.io import build_meta, save_model

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s - %(levelname)s]  %(message)s"
)
logger = logging.getLogger(__name__)


def _train_grid(kind, X_train, y_train, *, random_state, cv, n_jobs, fit_params=None):

    tfidf = FeatureUnion(
        [
            ("char", TfidfVectorizer(analyzer="char", sublinear_tf=True)),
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

    param_grid = {
        "tfidf__char__ngram_range": [(1, 3), (2, 4)],
        "tfidf__char__min_df": [1, 3],
        "tfidf__char__analyzer": ["char", "char_wb"],
    }

    if kind == "svc":
        param_grid["clf__C"] = [0.1, 1.0, 10.0]
        pipeline = Pipeline(
            [
                ("tfidf", tfidf),
                ("clf", LinearSVC(class_weight="balanced", random_state=random_state)),
            ]
        )
    elif kind == "mnb":
        param_grid["clf__alpha"] = [0.1, 0.5, 1.0]
        param_grid["clf__fit_prior"] = [True, False]
        pipeline = Pipeline(
            [
                ("tfidf", tfidf),
                ("clf", MultinomialNB()),
            ]
        )
    elif kind == "lr":
        param_grid["clf__C"] = [0.1, 1.0, 10.0]
        pipeline = Pipeline(
            [
                ("tfidf", tfidf),
                (
                    "clf",
                    LogisticRegression(
                        solver="saga",
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    else:
        raise NotImplementedError("Kind not supported")

    logger.info(
        "Grid[%s]: %d combos × %d folds, n_jobs=%d (effective=%d)",
        kind,
        len(list(ParameterGrid(param_grid))),
        cv,
        n_jobs,
        effective_n_jobs(n_jobs),
    )

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        n_jobs=n_jobs,
        scoring="f1_macro",
    )
    grid.fit(X_train, y_train, **(fit_params or {}))

    return grid


def _build_mnb_lr(grid):
    return clone(grid.best_estimator_), grid.best_params_


def _build_svc(svc_grid, cv_cal):
    base = clone(svc_grid.best_estimator_)
    return (
        CalibratedClassifierCV(estimator=base, cv=cv_cal, n_jobs=1, ensemble=False),
        svc_grid.best_params_,
    )


def _fit(est, kind, X, y):
    if kind == "mnb":
        sw = compute_sample_weight(class_weight="balanced", y=y)
        return est.fit(X, y, clf__sample_weight=sw)
    return est.fit(X, y)


def _create_classification_report(model, X_test, y_test, mapping=None):
    y_pred = model.predict(X_test)
    labels = sorted(y_test.unique())

    if mapping:
        target_names = [f"{l} - {mapping.get(str(l), 'unknown')}" for l in labels]
    else:
        target_names = None

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )

    return report_dict


def train_model(
    data_path: Path, map_path: Path, destination: Path, version: str, config: dict
):

    logger.info(
        "Paths and configs:\n\n"
        + "Training Data: %s\n"
        + "Model Destination: %s\n"
        + "Mapping: %s\n"
        + "Config: %s\n",
        data_path,
        destination,
        map_path,
        json.dumps(config, indent=2),
    )

    df_raw = pd.read_csv(data_path)
    random_state = config["random_state"]
    test_size = config["test_size"]
    min_samples = config["min_samples"]
    cv = config["cv"]
    cv_cal = config["calibration_cv"]
    n_jobs = config["n_jobs"]
    feature_col = config["feature_col"]
    label_col = config["label_col"]
    mapping = load_category_map(map_path)

    validate_dataframe(df_raw, feature_col, label_col)

    df, dropped = drop_small_categories(df_raw, label_col, min_samples)
    X = df[feature_col]
    y = df[label_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info("Start training MNB/SVC models...")

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    mnb_grid = _train_grid(
        "mnb",
        X_train,
        y_train,
        random_state=random_state,
        cv=cv,
        n_jobs=n_jobs,
        fit_params={"clf__sample_weight": sample_weight},
    )
    svc_grid = _train_grid(
        "svc", X_train, y_train, random_state=random_state, cv=cv, n_jobs=n_jobs
    )
    lr_grid = _train_grid(
        "lr", X_train, y_train, random_state=random_state, cv=cv, n_jobs=n_jobs
    )

    logger.info("Training completed. Picking best model...")
    mnb_est, mnb_params = _build_mnb_lr(mnb_grid)
    lr_est, lr_params = _build_mnb_lr(lr_grid)
    svc_est, svc_params = _build_svc(svc_grid, cv_cal)

    mnb_score = mnb_grid.best_score_
    lr_score = lr_grid.best_score_
    svc_score = cross_val_score(
        clone(svc_est), X_train, y_train, cv=cv, scoring="f1_macro"
    ).mean()

    models = [
        (svc_est, "svc", svc_params, svc_score),
        (mnb_est, "mnb", mnb_params, mnb_score),
        (lr_est, "lr", lr_params, lr_score),
    ]
    est, kind, params, sel_score = max(models, key=lambda x: x[-1])
    logger.info(
        "Winnig Model: %s | Best Params: %s | Best F1: %.4f", kind, params, sel_score
    )

    # train eval model for score reporting
    eval_model = _fit(clone(est), kind, X_train, y_train)
    report = _create_classification_report(eval_model, X_test, y_test, mapping=mapping)
    with pd.option_context("display.unicode.east_asian_width", True):
        df_report = pd.DataFrame(report).T.round(4)
        logger.info("Classification Report: \n\n" + df_report.to_string() + "\n")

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
        "Sanity — final train f1: %.4f | eval train f1: %.4f", train_f1, eval_train_f1
    )
    if train_f1 < eval_train_f1 - 0.05:
        raise RuntimeError(
            f"final refit anomaly: {train_f1:.4f} vs {eval_train_f1:.4f}"
        )

    n_features, feature_breakdown = count_features(final_model)

    meta = build_meta(
        version=version,
        config=config,
        model_info={
            "kind": kind,
            "model_params": params,
        },
        data={
            "source": data_path.name,
            "sha256": file_sha256(data_path)[:16],
            "n_total": len(df_raw),
            "n_train_eval": len(X_train),
            "n_train_final": len(X),
            "n_test": len(X_test),
            "n_classes": int(y.nunique()),
            "dropped_classes": dropped,
            "n_features": n_features,
            "feature_breakdown": feature_breakdown,
        },
        metrics={
            "selection_f1_macro": sel_score,
            "test_f1_macro": report["macro avg"]["f1-score"],
            "test_accuracy": report["accuracy"],
            "train_f1_macro": train_f1,
        },
    )

    save_model(final_model, destination, meta, mapping=mapping)


if __name__ == "__main__":

    data_path, map_path, destination, version, config = get_resolved_args()

    train_model(data_path, map_path, destination, version, config)
