# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: .venv (3.10.14.final.0)
#     language: python
#     name: python3
# ---

# %%
import joblib
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV

if "ipykernel" in sys.modules:
    BASE_DIR = Path.cwd().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent

data_dir = BASE_DIR / "data"
model_dir = BASE_DIR / "models"

# %%
training_data = data_dir / "training_data.csv"
df = pd.read_csv(training_data)

# drop cats with sample size < 5
min_samples = 5
category_counts = df["cat_id"].value_counts()
valid_categories = category_counts[category_counts >= min_samples].index
df = df[df["cat_id"].isin(valid_categories)]

X = df["product_name"]
y = df["cat_id"]

# train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=100, stratify=y
)

# %%
# pipeline
pipeline = Pipeline(
    [
        ("tfidf", TfidfVectorizer(analyzer="char", sublinear_tf=True)),
        ("clf", MultinomialNB()),
    ]
)

param_grid = [
    {
        "clf": [MultinomialNB()],
        "clf__alpha": [0.1, 0.5, 1.0],
        "clf__fit_prior": [True, False],
        "tfidf__ngram_range": [(1, 3), (1, 4), (1, 5)],
        "tfidf__min_df": [1, 3, 5],
    },
    {
        "clf": [
            CalibratedClassifierCV(
                estimator=LinearSVC(class_weight="balanced", random_state=100)
            )
        ],
        "clf__estimator__C": [0.1, 1.0, 10.0],
        "tfidf__ngram_range": [(1, 3), (1, 4), (1, 5)],
        "tfidf__min_df": [1, 3, 5],
    },
]

# train with grid search
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring="f1_macro",
    verbose=2,
)

grid_search.fit(X_train, y_train)

# best model
print("Best Params:", grid_search.best_params_)
print("Best F1 Score:", grid_search.best_score_)

best_model = grid_search.best_estimator_

# %%
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# eval
print(f"Accuracy: {accuracy:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))


# %%
# save model
def load_category_map(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path, dtype=str)
    mapping = pd.Series(df["cat_path"].values, index=df["cat_id"]).to_dict()
    
    return mapping

cat_path = data_dir / "category_map.csv"
cat_map = load_category_map(cat_path)
model_path = model_dir / "tfidf_product_prediction.joblib"

model_package = {
    "pipeline": best_model,
    "mapping": cat_map,
}

joblib.dump(model_package, model_path)

# %%
# Top 3 Predictions
import csv

X_new = [
    "Logitech 羅技 G304 無線電競滑鼠 全新未拆",
    "Nike Air Max 運動休閒後背包 黑色",
    "Switch 薩爾達傳說 曠野之息 二手",
]

probs = best_model.predict_proba(X_new)

classes = best_model.classes_

top3_indices = np.argsort(probs, axis=1)[:, -3:][:, ::-1]

for i, item in enumerate(X_new):
    print(f"Input：【{item}】")

    for rank, idx in enumerate(top3_indices[i]):
        category = str(classes[idx])
        probability = probs[i, idx]
        print(f"   Top {rank+1}: {category} {cat_map[category]} with confidence: {probability:.1%}")
    print("-" * 30)

# %%
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=100, stratify=y
)

fractions = [0.1, 0.3, 0.5, 0.8, 1.0]
test_scores = []

for frac in fractions:
    if frac < 1.0:
        X_subset, _, y_subset, _ = train_test_split(
            X_train_full, y_train_full, train_size=frac, random_state=100, stratify=y_train_full
        )
    else:
        X_subset, y_subset = X_train_full, y_train_full

    best_model.fit(X_subset, y_subset)

    y_pred = best_model.predict(X_test)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")
    acc = accuracy_score(y_test, y_pred)
    test_scores.append([f1_macro, f1_weighted, acc])

# %%
# plot
f1_macro, f1_weighted, acc = zip(*test_scores)
plt.figure(figsize=(8, 5))
plt.plot(
    [int(len(X_train_full) * f) for f in fractions],
    f1_macro,
    "o-",
    color="b",
    linewidth=2,
    label="F1 Macro"
)
plt.plot(
    [int(len(X_train_full) * f) for f in fractions],
    f1_weighted,
    "o-",
    color="g",
    linewidth=2,
    label="F1 Weighted"
)
plt.plot(
    [int(len(X_train_full) * f) for f in fractions],
    acc,
    "o-",
    color="r",
    linewidth=2,
    label="Accuracy"
)
plt.title("Learning Curves")
plt.xlabel("Training Data Size")
plt.ylabel("Test Scores")
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend()
plt.show()
