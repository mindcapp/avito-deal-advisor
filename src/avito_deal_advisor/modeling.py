"""Общий контракт данных, модели и метрики эксперимента."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avito_deal_advisor.data import AUDIT, CATEGORICAL, FEATURES, NUMERIC, TARGET

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models/price")
MISSING = "__missing__"
MODEL_PRICE_PATTERN = (
    r"[$€£]|\b(?:usd|price|financ\w*|apr|down payment|per month|obo|msrp)\b"
    r"|\b\d[\d,.]*\s*(?:down|dollars?|/\s*(?:mo|month))\b"
)
FAMILIES = ("global_median", "segment_median", "ridge", "catboost")
SEED = 42


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_split(directory, name):
    schema = json.loads((directory / "feature_schema.json").read_text(encoding="utf-8"))
    expected = {"numeric": NUMERIC, "categorical": CATEGORICAL, "target": TARGET, "audit": AUDIT}
    if any(schema.get(key) != value for key, value in expected.items()):
        raise ValueError("Схема признаков отличается от контракта подготовки данных")
    frame = pd.read_parquet(directory / f"{name}.parquet", columns=AUDIT + FEATURES + [TARGET])
    price = frame[TARGET].to_numpy(dtype=float)
    if len(frame) < 2 or not (np.isfinite(price) & (price > 0)).all():
        raise ValueError(f"{name}: нужны хотя бы две строки с конечной положительной ценой")
    if frame[AUDIT].isna().any().any() or not frame.id.is_unique:
        raise ValueError(f"{name}: пустые поля аудита или повторяющиеся id")
    return frame


def check_order(earlier, later):
    if earlier.posting_date.max() >= later.posting_date.min():
        raise ValueError("Временные диапазоны выборок пересекаются или идут в обратном порядке")
    for key in ["id", "vehicle_group_id"]:
        if not set(earlier[key]).isdisjoint(later[key]):
            raise ValueError(f"Между выборками пересекаются {key}")


def price_like_model(values):
    return values.astype("string").str.contains(MODEL_PRICE_PATTERN, case=False, na=False)


def inputs(frame):
    x = frame[FEATURES].copy()
    x["model"] = x["model"].mask(price_like_model(x["model"]))
    x[NUMERIC] = x[NUMERIC].astype("float64")
    for name in CATEGORICAL:
        x[name] = x[name].astype("string").fillna(MISSING).astype(object)
    return x


def fit(kind, params, x, price):
    if kind in {"global_median", "segment_median"}:
        median = float(np.median(price))
        model = {"global": median, "manufacturer": {}, "segment": {}}
        if kind == "segment_median":
            sample = x[["manufacturer", "model"]].assign(price=price)
            sample = sample.loc[sample.manufacturer.ne(MISSING)]
            for name, keys, rows in [
                ("manufacturer", "manufacturer", sample),
                ("segment", ["manufacturer", "model"], sample.loc[sample.model.ne(MISSING)]),
            ]:
                stats = rows.groupby(keys).price.agg(["size", "median"])
                model[name] = stats.loc[stats["size"] >= params["min_count"], "median"].to_dict()
        return model

    target = np.log1p(price) if params["log_target"] else price
    if kind == "ridge":
        prep = ColumnTransformer(
            [
                (
                    "num",
                    make_pipeline(
                        SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                    ),
                    NUMERIC,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL),
            ]
        )
        model = make_pipeline(prep, Ridge(alpha=params["alpha"], solver="lsqr"))
    else:
        model = CatBoostRegressor(
            cat_features=CATEGORICAL,
            depth=params["depth"],
            iterations=params["iterations"],
            learning_rate=params["learning_rate"],
            max_ctr_complexity=params.get("max_ctr_complexity", 1),
            one_hot_max_size=params.get("one_hot_max_size", 16),
            border_count=params.get("border_count", 48),
            thread_count=params["threads"],
            random_seed=SEED,
            loss_function="RMSE",
            allow_writing_files=False,
            verbose=False,
        )
    return model.fit(x, target)


def predict(kind, model, params, x):
    if kind in {"global_median", "segment_median"}:
        price = np.array(
            [
                model["segment"].get(
                    (maker, name), model["manufacturer"].get(maker, model["global"])
                )
                for maker, name in zip(x.manufacturer, x.model, strict=True)
            ]
        )
    else:
        price = (
            model.predict(x, thread_count=params["threads"])
            if kind == "catboost"
            else model.predict(x)
        )
        if params["log_target"]:
            price = np.expm1(price)
    if not np.isfinite(price).all():
        raise ValueError(f"{kind}: прогноз содержит бесконечность или пропуск")
    return np.maximum(price, 0)


def metrics(actual, estimate):
    return {
        "mae": float(mean_absolute_error(actual, estimate)),
        "rmse": float(np.sqrt(np.mean(np.square(actual - estimate)))),
        "median_absolute_error": float(median_absolute_error(actual, estimate)),
        "r2": float(r2_score(actual, estimate)),
        "mae_log1p": float(mean_absolute_error(np.log1p(actual), np.log1p(estimate))),
        "rmse_log1p": float(np.sqrt(np.mean(np.square(np.log1p(actual) - np.log1p(estimate))))),
    }
