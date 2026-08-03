import joblib
import pandas as pd
import argparse
import math
import json
from datetime import datetime, timezone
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


def _load_training_data(path):
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError as e:
        print(f"Traininig data not found: {path}")
        raise
    except Exception as e:
        print(f"Unexpected Error: {e}")
        raise


def _load_category_map(path=None):
    if path:
        df = pd.read_csv(path, dtype=str)
        mapping = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
        return mapping
    return None


def _drop_small_categories(df, label, min_samples, cv, cv_cal, test_size):
    # lb = max(min_samples, math.ceil(cv / (1 - test_size)))
    # category_counts = df[label].value_counts()
    # valid_categories = category_counts[category_counts >= lb].index
    # result_df = df[df[label].isin(valid_categories)]

    required = math.ceil(max(cv, cv_cal) / (1 - test_size))
    min_samples = min_samples if min_samples is not None else required

    if min_samples < required:
        raise ValueError(
            f"--min_samples={min_samples} too low：cv={cv}, calibration_cv={cv_cal}, "
            f"test_size={test_size} requires {required} data points per category to do Stratified K-Fold."
        )

    category_counts = df[label].value_counts()
    valid_categories = category_counts[category_counts >= min_samples].index
    dropped = len(category_counts) - len(valid_categories)
    print(
        f"min_samples={min_samples} (auto={args.min_samples is None}), "
        f"dropped {dropped}/{len(category_counts)} classes"
    )
    result_df = df[df[label].isin(valid_categories)]

    return result_df


def _train_mnb_grid(X_train, y_train, vectorizer, cv):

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
        n_jobs=-1,
        scoring="f1_macro",
    )
    mnb_grid.fit(X_train, y_train, clf__sample_weight=sample_weight)

    return mnb_grid


def _train_svc_grid(X_train, y_train, vectorizer, random_state, cv):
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
        n_jobs=-1,
        scoring="f1_macro",
    )
    svc_grid.fit(X_train, y_train)

    return svc_grid


def _build_mnb(mnb_grid):
    return clone(mnb_grid.best_estimator_), mnb_grid.best_params_


def _build_svc(svc_grid, cv_cal):
    base = clone(svc_grid.best_estimator_)
    return (
        CalibratedClassifierCV(estimator=base, cv=cv_cal, ensemble=False),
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


def _save_model(
    model,
    destination,
    train_size,
    final_size,
    kind,
    best_params,
    best_scores,
    version,
    mapping=None,
):

    model_package = {
        "pipeline": model,
        "meta": {
            "version": version,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_train_eval": train_size,
            "n_train_final": final_size,
            "kind": kind,
            "best_params": best_params,
            "best_scores": best_scores,
        },
    }

    if mapping:
        model_package["mapping"] = mapping

    joblib.dump(model_package, destination)
    print(f"Model saved to {destination}.")
    model_info = model_package.copy()
    model_info.pop("pipeline", None)
    print(f"Model details: {json.dumps(model_info, ensure_ascii=False, indent=2)}")


def _print_classification_report(model, X_test, y_test, mapping=None):

    y_pred = model.predict(X_test)
    print("Classification Report:")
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
    print(
        classification_report(
            y_test, y_pred, labels=labels, target_names=target_names, zero_division=0
        )
    )
    return report


def train_model(args):

    df = _load_training_data(args.data)

    feature = args.X
    label = args.y
    random_state = args.random_state
    test_size = args.test_size
    destination = args.output
    min_samples = args.min_samples
    cv = args.cv
    cv_cal = args.cv_cal
    mapping = args.map
    mapping = _load_category_map(mapping)

    df = _drop_small_categories(df, label, min_samples, cv, cv_cal, test_size)
    X = df[feature]
    y = df[label]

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

    mnb_grid = _train_mnb_grid(X_train, y_train, tfidf, cv)
    svc_grid = _train_svc_grid(X_train, y_train, tfidf, random_state, cv)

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
    final_model = _fit(clone(est), kind, X, y)

    # without held-out set, final model sanity check
    assert list(final_model.classes_) == sorted(
        y.unique().astype(type(final_model.classes_[0]))
    ), "final model category mismatch"

    train_f1 = f1_score(y, final_model.predict(X), average="macro")
    eval_train_f1 = f1_score(y_train, eval_model.predict(X_train), average="macro")
    print(
        f"Sanity — final train f1: {train_f1:.4f} | eval train f1: {eval_train_f1:.4f}"
    )
    if train_f1 < eval_train_f1 - 0.05:
        raise RuntimeError(
            f"final refit anomaly: {train_f1:.4f} vs {eval_train_f1:.4f}"
        )

    _save_model(
        final_model,
        destination,
        len(X_train),
        len(X),
        kind,
        params,
        best_scores={
            "cv_f1_macro_selection": sel_score,
            "test_f1_macro": report["macro avg"]["f1-score"],
            "test_accuracy": report["accuracy"],
            "test_size": len(X_test),
        },
        version=args.version,
        mapping=mapping,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E-commerce NLP Categorizer Trainer")

    parser.add_argument(
        "--data",
        type=str,
        default="data/example_training_data.csv",
        help="Path to training data (csv)",
    )
    parser.add_argument(
        "--X", type=str, default="product_name", help="Feature column for training"
    )
    parser.add_argument(
        "--y", type=str, default="cat_id", help="Label column for training"
    )
    parser.add_argument(
        "--map", type=str, required=False, help="Path to mapping csv (optional)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/example_categorizer.joblib",
        help="Path to store the trained model",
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
        "--cv_cal",
        type=int,
        default=3,
        help="Folds for probability calibration (sigmoid needs few)",
    )
    parser.add_argument(
        "--min_samples",
        type=int,
        default=None,
        help="Drop classes below this count (auto-derived if omitted)",
    )

    args = parser.parse_args()

    train_model(args)
