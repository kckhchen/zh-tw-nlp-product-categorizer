import pytest
import csv
import os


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


def pytest_configure(config):
    model_path = config.getoption("--model-path")
    if model_path:
        os.environ["MODEL_PATH"] = model_path

    if config.getoption("--use-example"):
        os.environ["USE_EXAMPLE_MODEL"] = "true"


@pytest.fixture
def golden_data(request):
    DEFAULT_GOLDEN = [
        ("Logitech 羅技 G304 無線電競滑鼠", "1012"),
        ("Nike Air Force 1 全白 休閒鞋 男", "1214"),
        ("Apple iPhone 15 Pro Max 256G", "1110"),
        ("花王 蕾妮亞 零觸感特薄 衛生棉", "1310"),
        ("Nintendo Switch 薩爾達傳說 王國之淚", "1411"),
    ]

    file_path = request.config.getoption("--test")

    if file_path and os.path.exists(file_path):
        print(f"\n Tested on custom golden set: {file_path}")
        external_cases = []
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    external_cases.append((row[0], row[1]))
        return external_cases

    print("\n Tested against default golden set")
    return DEFAULT_GOLDEN
