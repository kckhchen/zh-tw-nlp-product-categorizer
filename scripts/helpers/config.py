import os
import math
import logging
import argparse
from pathlib import Path

EX_DATA_PATH = "data/example_training_data.csv"
EX_CAT_MAP_PATH = "data/example_cat_map.csv"
EX_OUTPUT = "models/example_categorizer.joblib"
EX_X = "product_name"
EX_Y = "cat_id"

logger = logging.getLogger(__name__)


def _validate_args(parser, args):
    required_args = ["data", "X", "y", "output"]
    example_args = required_args + ["map"]

    if args.use_example:
        provided = [arg for arg in example_args if getattr(args, arg) is not None]
        if provided:
            flags = ", ".join([f"--{arg}" for arg in provided])
            parser.error(f"flag --use-example cannot be used with : {flags}")
    else:
        missing_args = [arg for arg in required_args if getattr(args, arg) is None]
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


def _resolve_min_samples(requested_ms, cv, cv_cal, test_size):
    required = math.ceil(max(cv, cv_cal) / (1 - test_size))
    if requested_ms is None:
        min_samples = required
        min_samples_source = "auto"
    else:
        if requested_ms < required:
            raise ValueError(
                f"--min_samples={requested_ms} too low:"
                f"cv={cv}, calibration_cv={cv_cal}, test_size={test_size} "
                f"At least {required} data points per category required."
            )
        min_samples = requested_ms
        min_samples_source = "explicit"

    return min_samples, min_samples_source


def _check_paths(data_path, map_path, destination):
    if not data_path.exists():
        raise FileNotFoundError(f"--data does not exist: {data_path}")

    if map_path and not map_path.exists():
        raise FileNotFoundError(f"--map does not exist: {map_path}")

    if destination.exists():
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

    data_path, destination = (
        Path(data_path),
        Path(destination),
    )
    map_path = Path(map_path) if map_path else None

    _check_paths(data_path, map_path, destination)
    min_samples, min_samples_source = _resolve_min_samples(
        args.min_samples, args.cv, args.cv_cal, args.test_size
    )
    n_jobs = _resolve_n_jobs(args.n_jobs)

    return (
        data_path,
        map_path,
        destination,
        args.version,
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


def get_resolved_args():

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

    return _resolve_args(args)
