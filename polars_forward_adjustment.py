"""Polars-based forward-adjusted price calculation demo.

This script demonstrates two approaches to compute forward-adjusted stock prices
using Polars:

1. Forward adjustment by pre-computed adjustment factors.
2. Forward adjustment by iteratively applying corporate events
   (cash dividends, stock bonuses, and rights issues).

Running the script will:
- Generate sample price and event datasets.
- Execute both adjustment approaches.
- Run lightweight tests to validate the calculations.
- Print a comparison of the two approaches and usage instructions.

Usage:
    python polars_forward_adjustment.py

Dependencies:
    pip install polars
"""
from __future__ import annotations

import datetime as dt
from math import isclose
from typing import Dict, Iterable, List, Sequence

import polars as pl

PRICE_COLUMNS: Sequence[str] = ("open", "high", "low", "close")
VOLUME_COLUMNS: Sequence[str] = ("volume", "amount")
EVENT_COLUMNS: Sequence[str] = ("cash_dividend", "stock_ratio", "rights_ratio", "rights_price")


def calculate_forward_adjusted_by_factor(
    df: pl.DataFrame,
    *,
    factor_column: str = "factor",
    price_columns: Sequence[str] = PRICE_COLUMNS,
    volume_columns: Sequence[str] = VOLUME_COLUMNS,
) -> pl.DataFrame:
    """Calculate forward-adjusted prices by multiplying with a provided factor.

    前复权价 = 原始价 × 复权因子
    成交量/成交额按因子倒数缩放，以保持金额一致。

    Args:
        df: Polars DataFrame containing original price/volume columns and a
            forward adjustment factor column.
        factor_column: Name of the adjustment factor column.
        price_columns: Price columns that should be forward-adjusted.
        volume_columns: Quantity columns that should be scaled inversely.

    Returns:
        A new DataFrame containing the original columns plus *_forward columns
        for each adjusted series.
    """
    required_columns = set(price_columns) | set(volume_columns) | {factor_column}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in factor DataFrame: {sorted(missing)}")

    factor_expr = pl.col(factor_column).cast(pl.Float64)

    adjustments = [
        (pl.col(col).cast(pl.Float64) * factor_expr).alias(f"{col}_forward")
        for col in price_columns
    ]
    adjustments.extend(
        pl.when(factor_expr == 0.0)
        .then(pl.lit(0.0))
        .otherwise(pl.col(col).cast(pl.Float64) / factor_expr)
        .alias(f"{col}_forward")
        for col in volume_columns
    )

    return df.with_columns(adjustments)


def calculate_forward_adjusted_by_events(
    price_df: pl.DataFrame,
    events_df: pl.DataFrame,
    *,
    date_column: str = "date",
    price_columns: Sequence[str] = PRICE_COLUMNS,
    volume_columns: Sequence[str] = VOLUME_COLUMNS,
) -> pl.DataFrame:
    """Calculate forward-adjusted prices by iterating over corporate events.

    The adjustment factor for each event date is defined as:
        factor = (close + cash_dividend - rights_price × rights_ratio)
                 / (close × (1 + stock_ratio + rights_ratio))

    We iterate from the latest trading day backwards. When an event is
    encountered, the cumulative factor is updated so that earlier dates are
    scaled accordingly. Prices are multiplied by the cumulative factor, and
    volumes/amounts are divided to stay on the same notional base.

    Args:
        price_df: Daily price data.
        events_df: Corporate action events.
        date_column: Column name containing the trading date.
        price_columns: Price columns to adjust.
        volume_columns: Quantity columns to adjust inversely.

    Returns:
        A new DataFrame ordered by date (ascending) including:
        - step_factor: per-event factor applied when traversing backwards.
        - forward_factor: cumulative factor relative to the latest date.
        - *_forward: adjusted price and quantity columns.
    """
    required_price_columns = set(price_columns) | set(volume_columns) | {date_column, "close"}
    missing_price = required_price_columns - set(price_df.columns)
    if missing_price:
        raise ValueError(f"Missing required columns in price DataFrame: {sorted(missing_price)}")

    if date_column not in events_df.columns:
        raise ValueError(f"Missing '{date_column}' column in events DataFrame.")

    # Normalise date columns to pl.Date for reliable joins.
    price = price_df.with_columns(pl.col(date_column).cast(pl.Date))
    events = events_df.with_columns(pl.col(date_column).cast(pl.Date))

    # Ensure event metrics exist and fill missing values with 0.
    for column in EVENT_COLUMNS:
        if column not in events.columns:
            events = events.with_columns(pl.lit(0.0).alias(column))
        else:
            events = events.with_columns(pl.col(column).fill_null(0.0).cast(pl.Float64).alias(column))

    combined = price.join(events, on=date_column, how="left")
    combined = combined.with_columns([
        pl.col(column).fill_null(0.0).cast(pl.Float64).alias(column)
        for column in EVENT_COLUMNS
    ])

    denominator = pl.col("close") * (pl.lit(1.0) + pl.col("stock_ratio") + pl.col("rights_ratio"))
    event_condition = (
        (pl.col("cash_dividend") != 0.0)
        | (pl.col("stock_ratio") != 0.0)
        | (pl.col("rights_ratio") != 0.0)
    )
    step_factor_expr = (
        (pl.col("close") + pl.col("cash_dividend") - pl.col("rights_price") * pl.col("rights_ratio"))
        / denominator
    )

    combined = combined.with_columns(
        pl.when(event_condition & (denominator != 0.0))
        .then(step_factor_expr)
        .otherwise(1.0)
        .alias("step_factor")
    )

    combined = combined.sort(date_column, descending=True)
    combined = combined.with_columns(
        pl.col("step_factor")
        .shift(1)
        .fill_null(1.0)
        .cum_prod()
        .alias("forward_factor")
    )

    forward_expr = pl.col("forward_factor").cast(pl.Float64)
    adjustments = [
        (pl.col(col).cast(pl.Float64) * forward_expr).alias(f"{col}_forward")
        for col in price_columns
    ]
    adjustments.extend(
        pl.when(forward_expr == 0.0)
        .then(pl.lit(0.0))
        .otherwise(pl.col(col).cast(pl.Float64) / forward_expr)
        .alias(f"{col}_forward")
        for col in volume_columns
    )

    combined = combined.with_columns(adjustments)
    return combined.sort(date_column)


def generate_sample_price_data() -> pl.DataFrame:
    """Create sample daily price data for demonstration and testing."""
    dates = [
        dt.date(2024, 1, 2),
        dt.date(2024, 1, 3),
        dt.date(2024, 1, 4),
        dt.date(2024, 1, 5),
        dt.date(2024, 1, 8),
        dt.date(2024, 1, 9),
    ]
    return pl.DataFrame(
        {
            "date": dates,
            "open": [10.0, 10.2, 10.5, 10.3, 10.8, 11.0],
            "high": [10.5, 10.6, 10.7, 10.8, 11.0, 11.2],
            "low": [9.8, 10.1, 10.3, 10.2, 10.6, 10.9],
            "close": [10.2, 10.5, 10.6, 10.7, 10.9, 11.1],
            "volume": [10000, 11000, 12000, 13000, 12500, 13500],
            "amount": [102000, 115500, 127200, 139100, 136250, 149850],
        }
    )


def generate_sample_event_data() -> pl.DataFrame:
    """Create sample corporate action events for the demonstration."""
    return pl.DataFrame(
        {
            "date": [
                dt.date(2024, 1, 3),  # Rights issue
                dt.date(2024, 1, 4),  # Stock bonus
                dt.date(2024, 1, 8),  # Cash dividend
            ],
            "event_type": ["rights_issue", "stock_bonus", "cash_dividend"],
            "cash_dividend": [0.0, 0.0, 0.2],
            "stock_ratio": [0.0, 0.1, 0.0],
            "rights_ratio": [0.05, 0.0, 0.0],
            "rights_price": [9.8, 0.0, 0.0],
        }
    )


def compute_manual_forward_factors(price_df: pl.DataFrame, events_df: pl.DataFrame, date_column: str = "date") -> List[float]:
    """Compute expected forward factors using a straightforward Python loop.

    This helper mirrors the textbook backward iteration process and is used to
    validate the Polars implementations in unit tests.
    """
    events_lookup: Dict[dt.date, Dict[str, float]] = {}
    for row in events_df.to_dicts():
        events_lookup[row[date_column]] = {
            "cash_dividend": float(row.get("cash_dividend", 0.0) or 0.0),
            "stock_ratio": float(row.get("stock_ratio", 0.0) or 0.0),
            "rights_ratio": float(row.get("rights_ratio", 0.0) or 0.0),
            "rights_price": float(row.get("rights_price", 0.0) or 0.0),
        }

    price_records_asc = sorted(price_df.to_dicts(), key=lambda row: row[date_column])
    factors: Dict[dt.date, float] = {}
    cumulative = 1.0

    for row in reversed(price_records_asc):
        trade_date: dt.date = row[date_column]
        factors[trade_date] = cumulative
        event_data = events_lookup.get(trade_date)
        if not event_data:
            continue

        close_price = float(row["close"])
        if close_price == 0.0:
            continue

        cash_dividend = event_data["cash_dividend"]
        stock_ratio = event_data["stock_ratio"]
        rights_ratio = event_data["rights_ratio"]
        rights_price = event_data["rights_price"]

        denominator = close_price * (1.0 + stock_ratio + rights_ratio)
        if denominator == 0.0:
            continue

        step_factor = (close_price + cash_dividend - rights_price * rights_ratio) / denominator
        cumulative *= step_factor

    return [factors[row[date_column]] for row in price_records_asc]


def _assert_sequences_close(actual: Iterable[float], expected: Iterable[float], *, label: str, tol: float = 1e-9) -> None:
    """Helper assertion with a descriptive error message."""
    for index, (lhs, rhs) in enumerate(zip(actual, expected)):
        if not isclose(lhs, rhs, rel_tol=tol, abs_tol=tol):
            raise AssertionError(f"Mismatch for {label} at position {index}: {lhs} != {rhs}")


def test_calculate_forward_adjusted_by_factor() -> None:
    """Unit test for the factor-based forward adjustment implementation."""
    price_df = generate_sample_price_data()
    events_df = generate_sample_event_data()
    factors = compute_manual_forward_factors(price_df, events_df)

    df_with_factor = price_df.with_columns(pl.Series("factor", factors))
    result = calculate_forward_adjusted_by_factor(df_with_factor)

    _assert_sequences_close(result["factor"].to_list(), factors, label="factor")

    for column in PRICE_COLUMNS:
        expected = [value * factor for value, factor in zip(price_df[column].to_list(), factors)]
        _assert_sequences_close(result[f"{column}_forward"].to_list(), expected, label=f"{column}_forward")

    for column in VOLUME_COLUMNS:
        expected = [
            (value / factor if factor != 0.0 else 0.0)
            for value, factor in zip(price_df[column].to_list(), factors)
        ]
        _assert_sequences_close(result[f"{column}_forward"].to_list(), expected, label=f"{column}_forward")


def test_calculate_forward_adjusted_by_events() -> None:
    """Unit test for the event-based forward adjustment implementation."""
    price_df = generate_sample_price_data()
    events_df = generate_sample_event_data()
    expected_factors = compute_manual_forward_factors(price_df, events_df)

    result = calculate_forward_adjusted_by_events(price_df, events_df)
    _assert_sequences_close(result["forward_factor"].to_list(), expected_factors, label="forward_factor")

    for column in PRICE_COLUMNS:
        expected = [value * factor for value, factor in zip(price_df[column].to_list(), expected_factors)]
        _assert_sequences_close(result[f"{column}_forward"].to_list(), expected, label=f"{column}_forward")

    for column in VOLUME_COLUMNS:
        expected = [
            (value / factor if factor != 0.0 else 0.0)
            for value, factor in zip(price_df[column].to_list(), expected_factors)
        ]
        _assert_sequences_close(result[f"{column}_forward"].to_list(), expected, label=f"{column}_forward")


def test_two_methods_consistency() -> None:
    """Cross-check that the two calculation approaches agree for the sample."""
    price_df = generate_sample_price_data()
    events_df = generate_sample_event_data()
    factors = compute_manual_forward_factors(price_df, events_df)

    factor_result = calculate_forward_adjusted_by_factor(
        price_df.with_columns(pl.Series("factor", factors))
    ).select(["date"] + [f"{col}_forward" for col in PRICE_COLUMNS + VOLUME_COLUMNS])

    event_result = calculate_forward_adjusted_by_events(price_df, events_df).select(
        ["date"] + [f"{col}_forward" for col in PRICE_COLUMNS + VOLUME_COLUMNS]
    )

    merged = factor_result.join(event_result, on="date", suffix="_events")
    for column in PRICE_COLUMNS + VOLUME_COLUMNS:
        result_values = merged[f"{column}_forward"].to_list()
        event_values = merged[f"{column}_forward_events"].to_list()
        _assert_sequences_close(result_values, event_values, label=f"{column}_forward_consistency", tol=1e-9)


def run_all_tests() -> None:
    """Execute all unit tests defined in this module."""
    test_calculate_forward_adjusted_by_factor()
    test_calculate_forward_adjusted_by_events()
    test_two_methods_consistency()


USAGE_INSTRUCTIONS = """
使用说明:
1. 安装依赖: pip install polars
2. 运行脚本: python polars_forward_adjustment.py
3. 查看输出: 
   - 原始数据及事件信息
   - 方案1 (复权因子法) 的前复权结果
   - 方案2 (事件迭代法) 的前复权结果
   - 两种方法的结果差异对比
"""


def main() -> None:
    price_df = generate_sample_price_data()
    events_df = generate_sample_event_data()
    manual_factors = compute_manual_forward_factors(price_df, events_df)

    factor_input = price_df.with_columns(pl.Series("factor", manual_factors))
    factor_result = calculate_forward_adjusted_by_factor(factor_input)
    event_result = calculate_forward_adjusted_by_events(price_df, events_df)

    print("原始股票日线数据:")
    print(price_df)
    print("\n分红送配事件数据:")
    print(events_df)

    print("\n方案1 - 基于复权因子的前复权结果:")
    print(
        factor_result.select(
            ["date", "factor"]
            + [f"{col}_forward" for col in PRICE_COLUMNS + VOLUME_COLUMNS]
        )
    )

    print("\n方案2 - 基于事件逐步计算的前复权结果:")
    print(
        event_result.select(
            ["date", "step_factor", "forward_factor"]
            + [f"{col}_forward" for col in PRICE_COLUMNS + VOLUME_COLUMNS]
        )
    )

    comparison = factor_result.select(["date"] + [f"{col}_forward" for col in PRICE_COLUMNS + VOLUME_COLUMNS]).join(
        event_result.select(["date"] + [f"{col}_forward" for col in PRICE_COLUMNS + VOLUME_COLUMNS]),
        on="date",
        suffix="_events",
    )
    diff_columns = [
        (pl.col(f"{col}_forward") - pl.col(f"{col}_forward_events")).alias(f"{col}_diff")
        for col in PRICE_COLUMNS + VOLUME_COLUMNS
    ]

    print("\n两种方案的差异 (应为全零或接近零):")
    print(comparison.with_columns(diff_columns).select(["date"] + [f"{col}_diff" for col in PRICE_COLUMNS + VOLUME_COLUMNS]))

    print("\n运行内置测试...")
    run_all_tests()
    print("所有测试通过 ✅")

    print("\n" + USAGE_INSTRUCTIONS.strip())


if __name__ == "__main__":
    main()
