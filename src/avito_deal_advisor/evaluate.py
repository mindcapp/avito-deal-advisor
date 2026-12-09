"""Оценка зафиксированных моделей на test и анализ ошибок."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from avito_deal_advisor.data import FEATURES, TARGET
from avito_deal_advisor.modeling import (
    DATA_DIR,
    FAMILIES,
    MODEL_DIR,
    check_order,
    checksum,
    inputs,
    load_split,
    metrics,
    predict,
    write_json,
)

matplotlib.use("Agg")

SEGMENTS = {
    "price": [0, 100, 5_000, 15_000, 30_000, 60_000, np.inf],
    "vehicle_age": [0, 3, 8, 15, 25, np.inf],
    "odometer": [0, 25_000, 75_000, 150_000, 250_000, np.inf],
}


def error_analysis(frame, estimate):
    errors = frame[
        ["id", "posting_date", "manufacturer", "model", "vehicle_age", "odometer", TARGET]
    ].copy()
    errors["prediction"] = estimate
    errors["signed_error"] = estimate - errors.price
    errors["absolute_error"] = errors.signed_error.abs()
    tables = {}
    for key in [*SEGMENTS, "manufacturer"]:
        values = errors[key]
        if key in SEGMENTS:
            values = pd.cut(values, SEGMENTS[key], right=False)
        groups = values.astype("string").fillna("нет значения").rename("segment")
        tables[key] = errors.groupby(groups, sort=False).agg(
            rows=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            bias=("signed_error", "mean"),
        )
        order = groups.drop_duplicates()
        if key in SEGMENTS:
            order = [str(x) for x in values.cat.categories] + ["нет значения"]
        tables[key] = tables[key].loc[[label for label in order if label in tables[key].index]]
    worst = errors.sort_values(["absolute_error", "id"], ascending=[False, True]).head(25)
    return tables, worst


def plot_results(output, scores, tables, importance, actual, estimate, winner):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    pd.DataFrame(scores).T[["mae", "median_absolute_error"]].plot.barh(ax=axes[0])
    axes[0].set(xlabel="Ошибка, USD", title="Test · ошибки моделей")
    axes[1].hexbin(np.log1p(actual), np.log1p(estimate), gridsize=42, bins="log", mincnt=1)
    limit = max(np.log1p(actual).max(), np.log1p(estimate).max())
    axes[1].plot([0, limit], [0, limit], "--", color="black", linewidth=1)
    axes[1].set(xlabel="log1p фактической цены", ylabel="log1p прогноза", title=winner)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    titles = {
        "price": "Фактическая цена, USD",
        "vehicle_age": "Возраст, лет",
        "odometer": "Пробег, миль",
        "manufacturer": "Производитель · 12 крупнейших групп",
    }
    for ax, (key, table) in zip(axes.flat, tables.items(), strict=True):
        if key == "manufacturer":
            table = table.nlargest(12, "rows")
        table[["mae", "median_absolute_error"]].plot.barh(ax=ax)
        ax.set(title=titles[key], xlabel="Ошибка, USD", ylabel="")
    fig.tight_layout()
    fig.savefig(output / "segments.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    importance.sort_values().plot.barh(ax=ax)
    ax.set(title="Важность признаков CatBoost", xlabel="PredictionValuesChange", ylabel="")
    fig.tight_layout()
    fig.savefig(output / "feature_importance.png", dpi=150)
    plt.close(fig)


def evaluate(data_dir, output):
    manifest = json.loads((output / "training.json").read_text(encoding="utf-8"))
    for name, expected in manifest["inputs_sha256"].items():
        if checksum(data_dir / name) != expected:
            raise ValueError(f"{name} изменился после обучения")
    test = load_split(data_dir, "test")
    for name in ("train", "validation"):
        earlier = pd.read_parquet(
            data_dir / f"{name}.parquet", columns=["id", "posting_date", "vehicle_group_id"]
        )
        check_order(earlier, test)
    x_test, actual = inputs(test), test[TARGET].to_numpy()
    scores, estimates = {}, {}
    for kind in FAMILIES:
        artifact = output / f"{kind}.joblib"
        if checksum(artifact) != manifest["model_sha256"][kind]:
            raise ValueError(f"Файл модели {artifact.name} изменился после обучения")
        # Артефакты joblib загружаются только из своего локального прогона.
        estimator = joblib.load(artifact)
        estimates[kind] = predict(kind, estimator, manifest["selected"][kind]["params"], x_test)
        scores[kind] = metrics(actual, estimates[kind])
        if kind == "catboost":
            importance = pd.Series(
                estimator.feature_importances_, index=FEATURES, name="importance"
            )

    winner = manifest["winner"]
    tables, worst = error_analysis(test, estimates[winner])
    for key, table in tables.items():
        table.to_csv(output / f"errors_by_{key}.csv")
    worst.to_csv(output / "largest_errors.csv", index=False)
    importance.sort_values(ascending=False).to_csv(output / "feature_importance.csv")
    plot_results(output, scores, tables, importance, actual, estimates[winner], winner)
    report = {
        "test_rows": len(test),
        "test_sha256": checksum(data_dir / "test.parquet"),
        "training_manifest_sha256": checksum(output / "training.json"),
        "winner_on_validation": winner,
        "test": scores,
    }
    write_json(output / "evaluation.json", report)
    print(pd.DataFrame(scores).T.round(4).to_string())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    evaluate(args.data_dir, args.output)


if __name__ == "__main__":
    main()
