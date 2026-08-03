import pytest
import csv
import os

EXAMPLE_SET = "tests/example_golden_test_set.csv"
EXAMPLE_CAT_MAP = "data/example_cat_map.csv"


def _read_golden_set(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        cases = []
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2:
                cases.append((row[0], row[1]))
    return cases


def _read_cat_ids(file_path):
    cat_ids = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            cat_ids.append(row[0])
    return cat_ids


def pytest_addoption(parser):
    parser.addoption(
        "--test",
        action="store",
        default=None,
        help="Optional golden test dataset (csv)",
    )
    parser.addoption("--model-path", action="store", default=None, help="Model path")
    parser.addoption(
        "--use-example",
        action="store_true",
        help="Use example model (example_categorizer.joblib)",
    )
    parser.addoption("--map", action="store", help="Optional category map (csv)")
    parser.addoption(
        "--threshold",
        action="store",
        type=float,
        default=0.85,
        help="Threshold for golden set test",
    )


def pytest_configure(config):
    model_path = config.getoption("--model-path")
    use_example = config.getoption("--use-example")

    if model_path and use_example:
        raise pytest.UsageError("--model-path cannot be used with --use-example.")

    if model_path:
        os.environ["MODEL_PATH"] = model_path

    if use_example:
        os.environ["USE_EXAMPLE_MODEL"] = "true"


@pytest.fixture
def golden_data(request):

    file_path = request.config.getoption("--test")
    use_example = request.config.getoption("--use-example")

    if file_path and os.path.exists(file_path):
        print(f"\n Tested on custom golden set: {file_path}")
        return _read_golden_set(file_path)

    if use_example:
        print(f"\n Tested on example golden set: {EXAMPLE_SET}")
        return _read_golden_set(EXAMPLE_SET)

    else:
        print("No golden set selected or invalid path. Test skipped.")
        pytest.skip()


@pytest.fixture
def cat_map(request):

    file_path = request.config.getoption("--map")
    use_example = request.config.getoption("--use-example")

    if file_path and os.path.exists(file_path):
        print(f"\n Tested on custom mapping: {file_path}")
        return _read_cat_ids(file_path)

    if use_example:
        print(f"\n Tested on example mapping: {EXAMPLE_CAT_MAP}")
        return _read_cat_ids(EXAMPLE_CAT_MAP)

    else:
        print("No cat map selected or invalide path. Test skipped")
        pytest.skip()


@pytest.fixture
def threshold(request):
    return request.config.getoption("--threshold")


@pytest.fixture(scope="session", autouse=True)
def report_model():
    from app.main import model_path, model_meta

    print(f"\n Model: {model_path} (version={model_meta.get('version')})")
