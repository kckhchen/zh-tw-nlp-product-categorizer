# Mandarin (zh-TW) E-commerce NLP Classifier

This is an end-to-end NLP machine learning project. It trains a highly efficient text classification model using TF-IDF and SVM/MNB for **Mandarin (Traditional)** e-commerce product data. The project also includes a RESTful API service built with FastAPI for easy integration.

這是一個基於 TF-IDF 以及 SVM 架構的 NLP 機器學習專案，透過辨識使用者輸入的商品名稱自動對商品進行歸類。此專案亦有封裝成基於 FastAPI 製作的 API 介面供其他服務取用。

---

## Project Structure

```text
.
├── app
│   └── main.py                         # FastAPI app
├── data
│   ├── example_cat_map.csv             # example category map
│   └── example_training_data.csv       # example training dataset
├── models                              # model storage
│   └── .gitkeep                        # models are build artifacts, not tracked
├── scripts
│   ├── helpers
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── data.py
│   │   └── io.py
│   └── trainer.py                       # main training logic
├── tests
│   ├── conftest.py
│   ├── example_golden_test_set.csv      # example golden test set
│   ├── test_golden.py                   # golden set test
│   └── test_smoke.py                    # smoke test
├── .github/workflows/ci.yml
├── docker-compose.yml
├── Dockerfile
├── .dockerignore
├── .gitignore
├── LICENSE
├── pytest.ini
├── README.md
├── .env.example
├── requirements.txt
└── requirements-dev.txt
```

## Project Demo

Ensure Docker is installed and running on your machine, then simply run:
```bash
# clone and enter the repo
git clone https://github.com/kckhchen/zh-tw-nlp-product-categorizer.git
cd zh-tw-nlp-product-categorizer

# run Docker
docker compose up -d --build
```
This will have the lightweight example model built inside the Docker image and API set up at `localhost:8000`. You can check out `localhost:8000/docs` for the interactive API. 

## End-to-End Guide

### 1. Set up Environment
```bash
git clone https://github.com/kckhchen/zh-tw-nlp-product-categorizer.git
cd zh-tw-nlp-product-categorizer

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Model on Data
The training data should be a `.csv` including product names (features) and ground-truth categories (labels).

Then run the training script with the following flags:

```bash
python3 scripts/trainer.py \
  --data "path/to/training_data.csv" \
  --X "feature_col_name" \
  --y "label_col_name" \
  --output "path/to/model.joblib"
```

This will train the model on the `training_data.csv`, with features being `feature_col_name`, labels being `label_col_name`. The trained model will be stored at `model.joblib`. Model metadata `model.report.json` can be found under the same directory as the model for future references. 

Other optional flags will be listed below.

Alternatively, you can use the example data to test the script.

```bash
python3 scripts/trainer.py --use-example -v "example-v1"
```
This will automatically train the model on `data/example_training_data.csv` and store at `models/example_categorizer.joblib`. 

Here are all the available flags for the training script:

| flag | description | Required? |
| -------- | -------- | -------- |
| `--data` | Path to training data (`.csv`) | Y |
| `--X` | The feature column | Y |
| `--y` | The label column | Y |
| `--output` | The output model path (`.joblib`) | Y |
| `--map` | A map (`.csv`) to convert the label (*1) | N (default: `None`) |
| `--random-state` | An integer-valued random state | N (default: `100`) |
| `-v` `--version` | Version attached to the model metadata | N (default: `""`, empty string) |
| `--test-size` | A float between `0` and `1` to determine the proportion of test data | N (default: `0.2`) |
| `--cv` | Number of folds for `GridSearchCV` | N (default: `5`) |
| `--cv-cal` | Number of folds for `CalibratedClassifierCV` | N (default: `3`) |
| `--min-samples` | Sample size threshold under which a category is dropped | N (auto calculated(*3) if absent) |
| `--n-jobs` | Number of CPUs for parallel processing | N (auto calculated if absent) |
| `--use-example` | If present, use the example data/mapping/destination, etc. | N (default: `False`)(*2) |

(*1) The map has to be a `.csv` file (with a header row) where the first column contains the original label IDs, and the second column contains the corresponding human-readable category names. The reason behind this is that category labels in the training data are typically unreadable numeric IDs (e.g., `1010`) meant for the system. This map translates them into readable strings for the API output. If `--map` is omitted, the API will return `"UNKNOWN"` for the category field while `id` still works.

(*2) If `--use-example` is present, `--data`, `--X`, `--y`, `--output`, and `--map` are automatically set to the example value and **are not required anymore**. You can still tweak other arguments to change the behavior of the trainer.

(*3) Auto-derived as `ceil(max(cv, cv_cal) / (1 - test_size))` to guarantee `StratifiedKFold` can split every class. Categories below this threshold are dropped — check the `dropped_classes` field in the report JSON.

### 3. Run API Server
You can run the API server using either a local Python environment or Docker. Once started, the interactive API documentation will be available at `http://localhost:8000/docs`, where you can see all the API endpoints available.

**Option A: Local Environment**
```bash
# If you trained to a custom path in Step 2:
MODEL_PATH=path/to/model.joblib uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# If you used --use-example in Step 2, no prefix needed:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Option B: Docker Compose**

Copy and edit the `.env` file to set up your environment variables:
```bash
cp .env.example .env
```
Three environmental variables are available:
| variable | description | default values |
| -------- | -------- | -------- |
| `MODEL_DIR` | Path to the model directory on the machine. | falls back to `./models` |
| `MODEL_PATH` | Path to the predicting model (inside Docker). | falls back to the baked-in example model |
| `USE_EXAMPLE_MODEL` | If `True`, overwrites `MODEL_PATH` and use the baked-in example model. | `False` |

Then, ensure Docker is installed and running, then start the service in the background:

```bash
docker compose up -d --build
```

To stop the Docker service:
```bash
docker compose down
```

Also, this `Dockerfile` will have the example model baked in so you don't have to train a separate example model.

> [!IMPORTANT]
> When using Docker, `MODEL_PATH` must be the file path **inside the container**. `MODEL_DIR` on the host is mounted to `/models`, so a model at `${MODEL_DIR}/my_model.joblib` is referenced as `MODEL_PATH=/models/my_model.joblib`. If `MODEL_PATH` is unset, the example model baked into the image is used.

## API Usage

You can send a `POST` request to the API endpoint `/api/v1/predict` for a single prediction. The API will response with the Top-3 predictions along with a probability for each prediction. For example:

### Request
```bash
curl -X 'POST' \
  'http://localhost:8000/api/v1/predict' \
  -H 'Content-Type: application/json' \
  -d '{
  "product_name": "羅技滑鼠"
}'
```

### Response
```json
{
  "product_name": "羅技滑鼠",
  "predictions": [
    {
      "id": "1814",
      "category": "鍵盤與滑鼠",
      "probability": 0.8690318147202295
    },
    {
      "id": "2310",
      "category": "零食和飲料",
      "probability": 0.03390267426429417
    },
    {
      "id": "1817",
      "category": "戶外園藝用品",
      "probability": 0.03184721139880785
    }
  ],
  "model_version": "docker-build"
}
```

Other API services include `/api/v1/predict/batch` for batch prediction, `/api/v1/model/info` for information about the model and training data, and `/health` and `/health/ready` for API health check. For more information, visit `/docs` for the interactive interface.

## Testing
To ensure the model's reliability before deployment, this project implements a Golden Set Testing and a Smoke Testing mechanism using `pytest`. The golden set test evaluates whether the API can correctly return the expected category within its Top-3 predictions. The smoke test evaluates whether the API responses correctly and whether the IDs align.

You can run the test suite using the default golden set data or provide your own `.csv` test set for your model. First, install the requirements for testing:

```bash
pip install -r requirements-dev.txt
```

Then run either of the following commands:
```bash
# Run with your custom model, test set and threshold. --map is optional.
pytest --test "path/to/golden_set.csv" \
  --map "path/to/cat_map.csv" \
  --model-path "path/to/model.joblib" \
  --threshold 0.85 -v -s

# Run with an example golden test set
# (need to have the example model inside models/ first)
pytest --use-example -v -s
```

## Pipeline Structure

### Feature Extraction: TF-IDF

The pipeline utilizes the TF-IDF model to extract text features. Since Traditional Chinese e-commerce product data often comprise a mix of Chinese characters and English words (brand names and product models), the TF-IDF model needs to be able to accommodate both.

The TF-IDF model used in this project involves a `FeatureUnion` of two separate vectorizers. The `char`/`char_wb` vectorizer aims to capture Chinese words and characters with tunable parameters `ngram_range` and `min_df`. The `word` vectorizer (with `token_pattern=r"[A-Za-z0-9]+"`) serves as feature extractor for English words and numerics, targating brand names and product model names.

### Classifier: Calibrated `LinearSVC`/`MNB`

This project trains the model with `Multinomial Naive Bayes (MNB)` / Calibrated `LinearSVC`. `MNB` serves as the baseline model and is trained with balanced sample weights to mimic the `class_weight="balanced"` parameter in `LinearSVC`. Winning models and parameter combinations from `GridSearchCV` in each group are later compared again to determine the final model. The metric for comparison used here is `f1_macro` to address the potential class imbalance problem.

The winning `LinearSVC` configuration is wrapped in `CalibratedClassifierCV` to output predictions with probabilities before the final comparison, so the score used for model selection reflects the calibrated model that will actually be shipped, not the uncalibrated one.

### Hyperparameter Tuning
`GridSearchCV` is used to tune the following hyperparameters:

| Model | Parameter | Candidate Values |
| :--- | :--- | :--- |
| **MNB** | `alpha` | `[0.1, 0.5, 1.0]` |
| **MNB** | `fit_prior` | `[True, False]` |
| **LinearSVC** | `C` | `[0.1, 1.0, 10.0]` |
| **TF-IDF (char)** | `ngram_range` | `[(1, 3), (2, 4)]` |
| **TF-IDF (char)** | `min_df` | `[1, 3]` |
| **TF-IDF (char)** | `analyzer` | `["char", "char_wb"]` |

### Full-Data Refit

Before the final model is packaged and stored, it goes through a final re-training on all the data provided to achieve best quality. **Please remember to hold out data for individual testing and golden set testing.**

## Miscellanea

### Confidence & Abstention

The API returns raw probabilities without applying any confidence threshold. Out-of-domain inputs will still receive a top-3 prediction, potentially with low probabilities. Threshold policy is intentionally left to the calling service, since the acceptable confidence level depends on the downstream use case.

### Performance on Internal Dataset
Although the interal training data is kept private, the pipeline was benchmarked on our real-world internal dataset (a noisy Taiwanese e-commerce marketplace dataset) of ~24,000 records across 84 categories. The final model (Calibrated `LinearSVC`) achieved a Macro F1-score of ~0.72, demonstrating its robustness in handling imbalanced, mixed-language e-commerce text data. 

### Example Dataset
The example dataset is synthetic (LLM-generated) and released under the same MIT license. The internal benchmark dataset is proprietary and not included.