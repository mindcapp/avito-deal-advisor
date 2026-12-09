"""Обучение на train и выбор конфигураций по MAE на validation."""

import argparse
import importlib.metadata
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from avito_deal_advisor.data import TARGET
from avito_deal_advisor.modeling import (
    DATA_DIR,
    MODEL_DIR,
    MODEL_PRICE_PATTERN,
    SEED,
    check_order,
    checksum,
    fit,
    inputs,
    load_split,
    metrics,
    predict,
    price_like_model,
    write_json,
)


def grid(threads):
    yield "global_median", {}
    for count in (20, 50):
        yield "segment_median", {"min_count": count}
    for logarithm in (False, True):
        for alpha in (1, 30):
            yield "ridge", {"alpha": alpha, "log_target": logarithm}
        for depth in (5, 7):
            yield (
                "catboost",
                {
                    "depth": depth,
                    "log_target": logarithm,
                    "iterations": 180,
                    "max_ctr_complexity": 1,
                    "one_hot_max_size": 16,
                    "border_count": 48,
                    "learning_rate": 0.1,
                    "threads": threads,
                },
            )


def train(data_dir, output, threads=2):
    if threads < 1:
        raise ValueError("Число потоков должно быть положительным")
    train_set, validation = (load_split(data_dir, key) for key in ("train", "validation"))
    check_order(train_set, validation)
    x_train, x_val = inputs(train_set), inputs(validation)
    y_train, y_val = (frame[TARGET].to_numpy() for frame in (train_set, validation))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        selected, trials = {}, []
        for kind, params in grid(threads):
            estimator = fit(kind, params, x_train, y_train)
            estimate = predict(kind, estimator, params, x_val)
            trial = {"model": kind, "params": params, "validation": metrics(y_val, estimate)}
            trials.append(trial)
            mae = trial["validation"]["mae"]
            print(f"{kind} {params}: validation MAE = {mae:,.2f} USD", flush=True)
            if kind not in selected or mae < selected[kind]["validation"]["mae"]:
                selected[kind] = trial
                artifact = staging / f"{kind}.joblib"
                joblib.dump(estimator, artifact)
        winner = min(selected, key=lambda kind: selected[kind]["validation"]["mae"])
        manifest = {
            "selection_metric": "mae_usd",
            "seed": SEED,
            "python": platform.python_version(),
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "catboost", "joblib")
            },
            "trained_on": len(train_set),
            "validated_on": len(validation),
            "inputs_sha256": {
                name: checksum(data_dir / name)
                for name in ("train.parquet", "validation.parquet", "feature_schema.json")
            },
            "feature_rules": {
                "model_price_pattern": MODEL_PRICE_PATTERN,
                "masked_model_train": int(price_like_model(train_set.model).sum()),
                "masked_model_validation": int(price_like_model(validation.model).sum()),
            },
            "winner": winner,
            "selected": selected,
            "trials": trials,
            "model_sha256": {kind: checksum(staging / f"{kind}.joblib") for kind in selected},
        }
        write_json(staging / "training.json", manifest)
        for name in [*(f"{kind}.joblib" for kind in selected), "training.json"]:
            (staging / name).replace(output / name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    train(args.data_dir, args.output, args.threads)


if __name__ == "__main__":
    main()
