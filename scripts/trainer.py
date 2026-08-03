import joblib
import pandas as pd
import argparse
import math
import json
from datetime import datetime, timezone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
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


def _decide_best_model(mnb_grid, svc_grid, X, y, cv):
    print("MNB Best Params:", mnb_grid.best_params_)
    print("MNB Best F1 Score:", mnb_grid.best_score_)
    print("SVC Best Params:", svc_grid.best_params_)
    print("SVC Best F1 Score:", svc_grid.best_score_)

    if svc_grid.best_score_ >= mnb_grid.best_score_:
        # if svc is the better model, calibrated so that it outputs probs
        best_svc = svc_grid.best_estimator_
        calibrated_svc = CalibratedClassifierCV(estimator=best_svc, cv=cv)
        calibrated_svc.fit(X, y)

        best_model = calibrated_svc
        best_score = svc_grid.best_score_
        best_params = svc_grid.best_params_
        print(f"Best Model: SVC ({best_score:.4f})")
    else:
        best_model = mnb_grid.best_estimator_
        best_score = mnb_grid.best_score_
        best_params = mnb_grid.best_params_
        print(f"Best Model: MNB ({best_score:.4f})")

    return best_model, best_params, best_score


def _save_model(
    model,
    destination,
    train_size,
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
            "n_train": train_size,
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
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}\n")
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
    mapping = args.map
    destination = args.output

    # drop cats with sample size < 5
    min_samples = max(args.min_samples, math.ceil(args.cv / (1 - test_size)))
    category_counts = df[label].value_counts()
    valid_categories = category_counts[category_counts >= min_samples].index
    df = df[df[label].isin(valid_categories)]

    X = df[feature]
    y = df[label]

    # train-test split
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

    cv = args.cv
    mnb_grid = _train_mnb_grid(X_train, y_train, tfidf, cv)
    svc_grid = _train_svc_grid(X_train, y_train, tfidf, random_state, cv)

    best_model, best_params, best_score = _decide_best_model(
        mnb_grid, svc_grid, X, y, cv
    )

    mapping = _load_category_map(mapping)

    report = _print_classification_report(best_model, X_test, y_test, mapping=mapping)

    final_model = clone(best_model).fit(X, y)

    _save_model(
        final_model,
        destination,
        len(X_train),
        best_params,
        best_scores={
            "cv_f1_macro_selection": best_score,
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

    parser.add_argument("--cv", type=int, default=5, help="K-Fold for CV")

    parser.add_argument("--min-samples", type=int, default=5, help="Category threshold")

    args = parser.parse_args()

    train_model(args)
