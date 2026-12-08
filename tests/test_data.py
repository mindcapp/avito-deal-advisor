import hashlib
import json

import pandas as pd
import pytest

from avito_deal_advisor.data import (
    AUDIT,
    COLUMNS,
    FEATURES,
    TARGET,
    load_csv,
    normalize_vin,
    prepare,
    run,
    temporal_split,
)

VIN = "1HGCM82633A004352"


def listing(id_, **kwargs):
    return {
        **dict.fromkeys(COLUMNS, ""),
        "id": str(id_),
        "price": "12000",
        "year": "2000",
        "odometer": "25000",
        "manufacturer": "Honda",
        "model": "Accord",
        "state": "ca",
        "region": "sacramento",
        "posting_date": "2021-04-04T22:00:00-0700",
        **kwargs,
    }


def frame(*rows):
    return pd.DataFrame(rows, columns=COLUMNS, dtype="string")


def save(path, data):
    data.to_csv(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_input_validation(tmp_path):
    path = tmp_path / "input.csv"
    checksum = save(path, frame(listing(1)).drop(columns="VIN"))
    with pytest.raises(ValueError, match="SHA-256"):
        load_csv(path, "0" * 64)
    with pytest.raises(ValueError, match="отсутствуют.*VIN"):
        load_csv(path, checksum)
    checksum = save(path, frame(listing("bad")))
    with pytest.raises(ValueError, match="Поле id"):
        load_csv(path, checksum)


def test_prices_and_numeric_cleanup():
    rows = frame(
        listing(1, price="0"),
        listing(2, price="-1"),
        listing(3, price="NaN?"),
        listing(4, price="10000000"),
        listing(5, price="2000000", year="90000", odometer="-1"),
        listing(6, year="2022"),
        listing(7, year="2000"),
        listing(8, price="9", posting_date="bad", year="90000"),
    )
    cleaned, stats = prepare(rows)
    assert cleaned.id.tolist() == ["5", "6", "7"]
    assert pd.isna(cleaned.iloc[0].vehicle_age)
    assert pd.isna(cleaned.iloc[0].odometer)
    assert cleaned.vehicle_age.iloc[1:].tolist() == [0, 21]
    assert stats["excluded"] == {
        "missing_or_invalid_price": 1,
        "nonpositive_price": 2,
        "extreme_price": 1,
        "missing_or_invalid_publication_date": 1,
        "same_vin_and_snapshot": 0,
    }


def test_normalization_and_missing_vin():
    actual = normalize_vin(pd.Series([" " + VIN.lower() + " ", "I" * 17, "1234", None]))
    assert actual.iloc[0] == VIN
    assert actual.iloc[1:].isna().all()
    cleaned, _ = prepare(
        frame(
            listing(1, VIN=VIN),
            listing(2),
            listing(3, odometer=""),
            listing(4, odometer=""),
            listing(5, odometer="1"),
            listing(6, odometer="1"),
            listing(7, VIN=VIN, year="1970", odometer=""),
        )
    )
    groups = cleaned.set_index("id").vehicle_group_id
    assert groups["1"] == groups["2"] == f"vin:{VIN}"
    assert groups["3"] != groups["4"]
    assert groups["5"] == groups["6"]
    assert groups["7"] == "id:7"


def test_duplicate_snapshot_and_relisting():
    rows = frame(
        listing(1, VIN=VIN),
        listing(1, VIN=VIN),
        listing(2, VIN=VIN),
        listing(3, VIN=VIN, price="18000"),
    )
    cleaned, stats = prepare(rows)
    assert cleaned.id.tolist() == ["1", "3"]
    assert stats["vin_with_changes_in_price"] == 1
    assert stats["excluded"]["same_vin_and_snapshot"] == 1
    with pytest.raises(ValueError, match="Одному id"):
        prepare(frame(listing(1), listing(1, price="1")))


def split_fixture():
    return frame(
        listing(1, VIN=VIN),
        listing(2, VIN=VIN, price="11000", posting_date="2021-04-05"),
        listing(3, odometer="10", posting_date="2021-04-05"),
        listing(4, odometer="20", posting_date="2021-04-06"),
    )


def test_temporal_group_split():
    cleaned, _ = prepare(split_fixture())
    splits, stats = temporal_split(cleaned)
    assert [subset.id.tolist() for subset in splits.values()] == [["1"], ["3"], ["4"]]
    assert stats["conflicting_groups"] == 1
    assert stats["excluded_group_conflicts"] == 1
    assert all(stats["leakage_checks"].values())
    assert not set(FEATURES).intersection([TARGET, *AUDIT])


def test_pipeline_parquet_is_reproducible(tmp_path):
    path = tmp_path / "fixture.csv"
    checksum = save(path, split_fixture())
    a, b = tmp_path / "first", tmp_path / "second"
    first, second = run(path, a, checksum), run(path, b, checksum)
    assert first == second
    assert first["raw_rows"] == first["after_cleaning"] == 4
    for name in ["train", "validation", "test"]:
        left = pd.read_parquet(a / f"{name}.parquet")
        right = pd.read_parquet(b / f"{name}.parquet")
        pd.testing.assert_frame_equal(left, right)
        assert left.columns.tolist() == AUDIT + FEATURES + [TARGET]
    schema = json.loads((a / "feature_schema.json").read_text())
    assert schema["numeric"] + schema["categorical"] == FEATURES
    assert json.loads((a / "preprocessing_report.json").read_text())["dataset_sha256"] == checksum
