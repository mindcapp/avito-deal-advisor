import numpy as np
import pandas as pd
import pytest

from avito_deal_advisor.data import AUDIT, CATEGORICAL, FEATURES, NUMERIC, TARGET
from avito_deal_advisor.evaluate import evaluate
from avito_deal_advisor.modeling import (
    check_order,
    fit,
    inputs,
    metrics,
    predict,
    write_json,
)
from avito_deal_advisor.train import train


def feature_rows(manufacturer, model):
    return pd.DataFrame(
        {
            **dict.fromkeys(CATEGORICAL, "known"),
            "manufacturer": manufacturer,
            "model": model,
            "vehicle_age": 8,
            "odometer": 95_000,
        }
    )


def test_segment_fallback_uses_train_counts():
    x = inputs(feature_rows(["a", "a", "a", "b"], ["x", "x", "z", "x"]))
    param = {"min_count": 2}
    fitted = fit("segment_median", param, x, np.array([10, 30, 60, 100]))
    new = inputs(feature_rows(["a", "a", "b", "c", None], ["x", "z", "x", "x", None]))
    np.testing.assert_array_equal(
        predict("segment_median", fitted, param, new), [20, 30, 45, 45, 45]
    )


def test_dollar_metrics():
    result = metrics(np.array([10.0, 20.0, 30.0]), np.array([10.0, 15.0, 40.0]))
    assert result["mae"] == result["median_absolute_error"] == 5
    assert result["rmse"] == pytest.approx((125 / 3) ** 0.5)
    assert result["r2"] == pytest.approx(0.375)


def test_features_exclude_price_and_audit():
    rows = feature_rows(["a", None], ["Accord $125 / mo", "Mazda 3"]).assign(
        price=[10, 20],
        id=["1", "2"],
        vehicle_group_id=["a", "b"],
        posting_date="2021-04-04",
    )
    x = inputs(rows)
    assert x.columns.tolist() == FEATURES
    assert x.manufacturer.iloc[1] == "__missing__"
    assert x.model.tolist() == ["__missing__", "Mazda 3"]
    assert not set(AUDIT + [TARGET]) & set(x.columns)


def test_split_guard_rejects_repeated_vehicle():
    early = pd.DataFrame(
        {
            "id": ["1"],
            "posting_date": ["2021-04-04"],
            "vehicle_group_id": ["same"],
        }
    )
    late = early.assign(id=["2"], posting_date=["2021-04-05"])
    with pytest.raises(ValueError, match="vehicle_group_id"):
        check_order(early, late)


def test_experiment_reproducibility(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    write_json(
        data / "feature_schema.json",
        {"numeric": NUMERIC, "categorical": CATEGORICAL, "target": TARGET, "audit": AUDIT},
    )
    for i, name in enumerate(("train", "validation", "test")):
        frame = feature_rows(["a", "a", "b", "b"], ["x", "x", "y", "y"])
        frame["vehicle_age"] = [5, 6, 8, 2]
        frame["price"] = [500, 1400, 1900, 2200]
        frame["posting_date"] = pd.Timestamp(2021, 4, 4 + i)
        frame["id"] = [f"{i}-{j}" for j in range(len(frame))]
        frame["vehicle_group_id"] = frame.id
        if name != "test":
            frame.to_parquet(data / f"{name}.parquet")
    monkeypatch.setattr(
        "avito_deal_advisor.train.grid",
        lambda _: iter(
            [
                ("global_median", {}),
                ("segment_median", {"min_count": 2}),
                ("ridge", {"alpha": 1, "log_target": True}),
                (
                    "catboost",
                    {
                        "depth": 2,
                        "iterations": 3,
                        "threads": 1,
                        "learning_rate": 0.1,
                        "log_target": False,
                    },
                ),
            ]
        ),
    )
    first, second = tmp_path / "first", tmp_path / "second"
    a, b = train(data, first), train(data, second)
    assert a["trials"] == b["trials"]
    assert a["winner"] == b["winner"]
    frame.to_parquet(data / "test.parquet")
    assert evaluate(data, first)["test"] == evaluate(data, second)["test"]
    assert (first / "feature_importance.png").stat().st_size > 0
    assert (first / "largest_errors.csv").is_file()
