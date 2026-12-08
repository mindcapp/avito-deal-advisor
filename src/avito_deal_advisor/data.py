"""Подготовка объявлений Craigslist для регрессии цены."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

SOURCE = Path("data/raw/craigslist-vehicles.csv")
OUTPUT = Path("data/processed")
SHA256 = "54c60e20aa494a73f7f9170bff1e38b4800472b767cab8f9dab7da5dcc261a5c"
SOURCE_REVISION = "18512652d41f60c74b597e36500c14b0b7b057d3"
NUMERIC = ["vehicle_age", "odometer"]
CATEGORICAL = [
    "manufacturer",
    "model",
    "condition",
    "fuel",
    "transmission",
    "drive",
    "cylinders",
    "title_status",
    "type",
    "state",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "price"
AUDIT = ["id", "posting_date", "vehicle_group_id"]
RAW_NUMERIC = ["price", "year", "odometer"]
COLUMNS = ["id", "VIN", "posting_date", "region", *RAW_NUMERIC, *CATEGORICAL]
FINGERPRINT = ["manufacturer", "model", "year", "odometer", "state", "region"]
SPLITS = ["train", "validation", "test"]
FRACTIONS = (0.70, 0.85)
EXTREME_CAP = 10_000_000
MIN_YEAR = 1886


def normalize_vin(values: pd.Series) -> pd.Series:
    """Распознаёт формат VIN, введённый для автомобилей с 1981 модельного года."""
    vin = values.astype("string").str.upper().str.replace(r"\s+", "", regex=True)
    valid = vin.str.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", na=False)
    repeated = vin.str.fullmatch(r"(.)\1{16}", na=False)
    return vin.where(valid & ~repeated)


def load_csv(path: Path, expected_sha256: str) -> tuple[pd.DataFrame, str]:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha256.lower():
            raise ValueError(f"SHA-256 файла {path}: ожидался {expected_sha256}, получен {actual}")
        stream.seek(0)
        columns = pd.read_csv(stream, nrows=0).columns
        if missing := sorted(set(COLUMNS) - set(columns)):
            raise ValueError(f"В CSV отсутствуют обязательные столбцы: {', '.join(missing)}")
        stream.seek(0)
        frame = pd.read_csv(stream, usecols=COLUMNS, dtype="string")[COLUMNS]
    frame["id"] = frame["id"].str.strip()
    if not frame["id"].str.fullmatch(r"[0-9]+", na=False).all():
        raise ValueError("Поле id должно содержать непустые цифровые идентификаторы")
    return frame, actual


def price_profile(price: pd.Series) -> dict:
    return {
        "rows": len(price),
        "min": float(price.min()) if len(price) else None,
        "max": float(price.max()) if len(price) else None,
        "median": float(price.median()) if len(price) else None,
        "1_to_99": int(price.between(1, 100, inclusive="left").sum()),
        "100k_to_under_1m": int(price.between(100_000, 1_000_000, inclusive="left").sum()),
        "1m_to_under_10m": int(price.between(1_000_000, EXTREME_CAP, inclusive="left").sum()),
        "10m_or_more": int(price.ge(EXTREME_CAP).sum()),
    }


def identify_vehicles(frame: pd.DataFrame) -> pd.Series:
    """Строгий ключ характеристик дополняет VIN при однозначном совпадении."""
    groups = "id:" + frame["id"]
    known = frame["VIN"].notna()
    groups.loc[known] = "vin:" + frame.loc[known, "VIN"]
    complete = frame[FINGERPRINT].notna().all(axis=1) & frame["odometer"].gt(0).fillna(False)
    fingerprints = frame.loc[complete, FINGERPRINT]
    # JSON сохраняет границы полей даже при наличии разделителей в модели.
    if fingerprints.empty:
        return groups
    records = fingerprints.astype("string").itertuples(index=False, name=None)
    keys = pd.Series(
        (json.dumps(row, ensure_ascii=False) for row in records),
        index=fingerprints.index,
    )
    known_pairs = pd.DataFrame({"key": keys, "vin": frame.loc[complete, "VIN"]}).dropna()
    by_key = known_pairs.groupby("key")["vin"]
    counts = by_key.nunique()
    single = by_key.first().loc[counts.eq(1)]
    unknown_keys = keys.loc[~known.loc[complete]]
    matched = unknown_keys.map(single).astype("string")
    linked = matched.dropna()
    groups.loc[linked.index] = "vin:" + linked
    unmatched = matched[matched.isna()].index
    groups.loc[unmatched] = unknown_keys.loc[unmatched].map(
        lambda key: "attributes:" + hashlib.sha256(key.encode()).hexdigest()
    )
    return groups


def prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frame = frame.drop_duplicates().copy()
    if frame["id"].duplicated().any():
        raise ValueError("Одному id соответствуют разные исходные строки")
    for key in [*CATEGORICAL, "region"]:
        frame[key] = frame[key].str.strip().str.lower().replace("", pd.NA)

    bad_numeric = {}
    for key in RAW_NUMERIC:
        raw = frame[key].str.strip().replace("", pd.NA)
        parsed = pd.to_numeric(raw, errors="coerce").astype("Float64")
        parsed = parsed.where(np.isfinite(parsed))
        bad_numeric[key] = int((raw.notna() & parsed.isna()).sum())
        frame[key] = parsed
    local_day = frame["posting_date"].str.extract(r"^(\d{4}-\d{2}-\d{2})(?:T|$)")[0]
    day = pd.to_datetime(local_day, format="%Y-%m-%d", errors="coerce").astype("datetime64[ns]")
    bad_year = frame.year.notna() & (
        frame.year.lt(MIN_YEAR) | frame.year.gt(day.dt.year + 1) | frame.year.mod(1).ne(0)
    )
    bad_odometer = frame.odometer.notna() & (frame.odometer.lt(0) | frame.odometer.mod(1).ne(0))
    frame["year"] = frame.year.mask(bad_year | day.isna()).astype("Int16")
    frame["odometer"] = frame.odometer.mask(bad_odometer).astype("Float64")
    frame["vehicle_age"] = (day.dt.year - frame.year).clip(lower=0).astype("Int16")
    vin = normalize_vin(frame["VIN"])
    vin = vin.mask(frame.year.lt(1981).fillna(False))
    invalid_vin = int((frame.VIN.str.strip().fillna("").ne("") & vin.isna()).sum())
    frame["VIN"] = vin

    valid_positive = frame.price.gt(0).fillna(False)
    profile_before = price_profile(frame.loc[valid_positive, TARGET])
    excluded = {}
    keep = pd.Series(True, index=frame.index)
    for reason, mask in {
        "missing_or_invalid_price": frame.price.isna(),
        "nonpositive_price": frame.price.le(0).fillna(False),
        "extreme_price": frame.price.ge(EXTREME_CAP).fillna(False),
        "missing_or_invalid_publication_date": day.isna(),
    }.items():
        excluded[reason] = int((keep & mask).sum())
        keep &= ~mask
    survivors = frame.loc[keep].copy()
    profile_after = price_profile(frame.loc[valid_positive & frame.price.lt(EXTREME_CAP), TARGET])

    # Связи ищем также среди исключённых строк: они могут связать объявления одной машины.
    survivors["vehicle_group_id"] = identify_vehicles(frame).loc[survivors.index]
    survivors["local_day"] = day.loc[survivors.index]
    survivors = survivors.sort_values(["local_day", "posting_date", "id"])
    by_vin = survivors.dropna(subset="VIN").groupby("VIN")[TARGET].agg(["size", "nunique"])
    match_columns = ["VIN", "posting_date", TARGET, "year", "region", "odometer", *CATEGORICAL]
    repeated_snapshot = survivors.VIN.notna() & survivors.duplicated(match_columns)
    excluded["same_vin_and_snapshot"] = int(repeated_snapshot.sum())
    survivors = survivors.loc[~repeated_snapshot].copy()
    survivors["posting_date"] = survivors.pop("local_day")
    survivors["price"] = survivors.price.astype("float64")
    return survivors[AUDIT + FEATURES + [TARGET]], {
        "excluded": excluded,
        "invalid_numeric_tokens": bad_numeric,
        "invalid_year_to_null": int(bad_year.sum()),
        "invalid_odometer_to_null": int(bad_odometer.sum()),
        "unusable_nonempty_vin": invalid_vin,
        "rows_by_group_method": {
            k: int(v)
            for k, v in survivors.vehicle_group_id.str.split(":").str[0].value_counts().items()
        },
        "vin_with_multiple_ads": int(by_vin["size"].gt(1).sum()),
        "vin_with_changes_in_price": int(by_vin["nunique"].gt(1).sum()),
        "positive_prices_before_extreme_filter": profile_before,
        "positive_prices_after_extreme_filter": profile_after,
    }


def temporal_split(frame: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    cumulative = frame.groupby("posting_date").size().sort_index().cumsum()
    if len(cumulative) < 3:
        raise ValueError("Для временного разделения нужны хотя бы три разные даты")
    # Для каждой границы оставляем достаточно дней для остальных выборок.
    first = (cumulative.iloc[:-2] - len(frame) * FRACTIONS[0]).abs().argmin()
    second = (
        first + 1 + (cumulative.iloc[first + 1 : -1] - len(frame) * FRACTIONS[1]).abs().argmin()
    )
    train_end, validation_end = cumulative.index[[first, second]]
    period = frame.posting_date.gt(train_end).astype(int) + frame.posting_date.gt(validation_end)
    grouped = period.groupby(frame.vehicle_group_id)
    conflicts = int(grouped.nunique().gt(1).sum())
    keep = period.eq(grouped.transform("min"))
    splits = {}
    details = {}
    for index, key in enumerate(SPLITS):
        before = frame.loc[period.eq(index)]
        subset = frame.loc[period.eq(index) & keep].reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"Выборка {key} пуста после исключения пересекающихся машин")
        splits[key] = subset
        details[key] = {
            "before_group_filter": len(before),
            "excluded_group_conflicts": len(before) - len(subset),
            "rows": len(subset),
            "first_date": subset.posting_date.min().date().isoformat(),
            "last_date": subset.posting_date.max().date().isoformat(),
            "missing_features": {k: int(v) for k, v in subset[FEATURES].isna().sum().items()},
            "price_before_group_filter": price_profile(before[TARGET]),
            "price_after_group_filter": price_profile(subset[TARGET]),
        }

    all_rows = pd.concat(splits.values(), keys=SPLITS)
    checks = {
        "chronological": all(
            splits[a].posting_date.max() < splits[b].posting_date.min()
            for a, b in zip(SPLITS[:-1], SPLITS[1:], strict=True)
        ),
        "disjoint_groups": len(all_rows.groupby("vehicle_group_id").indices)
        == sum(subset.vehicle_group_id.nunique() for subset in splits.values()),
        "unique_ids": bool(all_rows.id.is_unique),
        "target_and_audit_excluded_from_features": not set(FEATURES).intersection([TARGET, *AUDIT]),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Нарушены инварианты временного разбиения: {checks}")
    return splits, {
        "train_end_inclusive": train_end.date().isoformat(),
        "validation_end_inclusive": validation_end.date().isoformat(),
        "conflicting_groups": conflicts,
        "excluded_group_conflicts": int((~keep).sum()),
        "splits": details,
        "leakage_checks": checks,
    }


def run(source: Path, output: Path, expected_sha256: str = SHA256) -> dict:
    raw, checksum = load_csv(source, expected_sha256)
    frame, cleaning = prepare(raw)
    splits, splitting = temporal_split(frame)
    schema = {
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
        "target": TARGET,
        "audit": AUDIT,
        "dtypes": {key: str(dtype) for key, dtype in frame.dtypes.items()},
    }
    report = {
        "pipeline_version": 1,
        "dataset_sha256": checksum,
        "source_revision": SOURCE_REVISION if checksum == SHA256 else None,
        "config": {
            "extreme_price_cap_exclusive_usd": EXTREME_CAP,
            "minimum_year": MIN_YEAR,
            "cutoff_fractions": FRACTIONS,
            "cross_period_policy": "keep_first_period_only",
            "fallback_key": FINGERPRINT,
        },
        "raw_rows": len(raw),
        "after_cleaning": len(frame),
        "raw_missing": {key: int(raw[key].str.strip().fillna("").eq("").sum()) for key in COLUMNS},
        "cleaning": cleaning,
        "exact_duplicate_rows": len(raw) - len(frame) - sum(cleaning["excluded"].values()),
        **splitting,
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        for key, subset in splits.items():
            subset.to_parquet(staging / f"{key}.parquet", engine="pyarrow", index=False)
        for key, payload in {"feature_schema": schema, "preprocessing_report": report}.items():
            (staging / f"{key}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        for name in [
            *(f"{key}.parquet" for key in SPLITS),
            "feature_schema.json",
            "preprocessing_report.json",
        ]:
            (staging / name).replace(output / name)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--sha256", default=SHA256)
    args = parser.parse_args()
    try:
        report = run(args.source, args.output, args.sha256)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Ошибка подготовки данных: {exc}\n")
    for key, detail in report["splits"].items():
        print(f"{key}: {detail['rows']:,}")
    print(f"Отчёт: {args.output / 'preprocessing_report.json'}")


if __name__ == "__main__":
    main()
