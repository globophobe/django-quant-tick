import logging
from contextlib import suppress
from datetime import datetime, timedelta
from decimal import Decimal
from typing import NamedTuple

import numpy as np
import pandas as pd
from pandas import DataFrame

from quant_tick.constants import Exchange

from .aggregate import TOTAL_FIELDS, filter_by_timestamp, zero_quantity_rows
from .calendar import get_min_time, iter_window
from .dataframe import has_column_group, is_decimal_close
from .volume_brackets import aggregate_volume_brackets, parse_volume_brackets

logger = logging.getLogger(__name__)
ZERO = Decimal(0)


def adaptive_warmup_bounds(reference, config):
    """The configured days preceding the reference's UTC day, end exclusive."""
    end = get_min_time(reference, "1d")
    return end - timedelta(days=config["moving_average_number_of_days"]), end


def parse_trade_count(value: object, *, venue: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{venue} trade count must be numeric, not Boolean")
    number = Decimal(str(value))
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"{venue} trade count must be an integer")
    return int(number)


def candles_to_data_frame(
    timestamp_from: datetime,
    timestamp_to: datetime,
    candles: list[dict] | DataFrame,
    reverse: bool = True,
    *,
    source: tuple[str, str, str] | None = None,
) -> DataFrame:
    """Select candles in range. Native fetches supply (venue, symbol, timeframe)."""
    data_frame = pd.DataFrame(candles)
    df = filter_by_timestamp(
        data_frame,
        timestamp_from,
        timestamp_to,
        inclusive=timestamp_from == timestamp_to,
    )
    if len(df):
        df.set_index("timestamp", inplace=True)
        if source is not None:
            # A diagnostic must never turn a usable venue response into a failed fetch.
            with suppress(Exception):
                _report_inconsistent_ohlc(df, *source)
    return df.iloc[::-1] if reverse else df


def _report_inconsistent_ohlc(frame, venue, symbol, timeframe):
    high, low = frame["high"], frame["low"]
    inconsistent = (
        (high < low)
        | (frame["open"] < low)
        | (frame["open"] > high)
        | (frame["close"] < low)
        | (frame["close"] > high)
    )
    count = int(inconsistent.sum())
    if count:
        example = frame.iloc[inconsistent.argmax()]
        logger.error(
            "Inconsistent OHLC in %s %s candles (%s)",
            venue,
            symbol,
            timeframe,
            extra={
                "affected_candles": count,
                "example_candle": {
                    "timestamp": example.name.isoformat(),
                    **{
                        field: str(example[field])
                        for field in ("open", "high", "low", "close")
                    },
                },
            },
        )


def validate_candle_timestamps(
    index: pd.DatetimeIndex, resolution_minutes: int | None, *, offset_minutes: int = 0
) -> None:
    """Reject malformed timestamps before interpreting absent candles as gaps."""
    if not index.is_unique:
        raise ValueError("Duplicate source candle timestamps.")
    if index.empty or not resolution_minutes:
        return
    shifted = index - pd.Timedelta(minutes=offset_minutes)
    if not (shifted == shifted.floor(f"{resolution_minutes}min")).all():
        raise ValueError(
            f"Source candle timestamps are not aligned to {resolution_minutes} minutes."
        )
    if not index.is_monotonic_increasing:
        raise ValueError("Source candle timestamps are not ordered.")


def resample_candles(
    data_frame: DataFrame,
    *,
    timestamp_from: datetime,
    timestamp_to: datetime,
    resolution_minutes: int,
    source_resolution_minutes: int | None = None,
    missing_candles_are_zero: bool = False,
) -> DataFrame:
    """Aggregate fully elapsed target intervals from source candles.

    Sources that omit zero-trade intervals may set missing_candles_are_zero.
    Their traded windows use observed prices and totals; wholly quiet windows
    remain absent. Other sources require every constituent candle. Observed
    timestamps must be unique and aligned to the source grid in either mode.
    Malformed timestamps raise instead of looking like absent provider data.
    Missing values remain unknown: endpoints use their own rows, and totals or
    extrema require that field on every observed constituent.
    """
    if data_frame.empty:
        return data_frame
    frame = data_frame.copy()
    source_resolution_minutes = source_resolution_minutes or _infer_resolution_minutes(
        frame.index
    )
    validate_candle_timestamps(frame.index, source_resolution_minutes)
    if not source_resolution_minutes:
        return data_frame.iloc[0:0].copy()
    if resolution_minutes % source_resolution_minutes != 0:
        raise ValueError("resolution_minutes must be a multiple of source resolution")
    expected_rows = resolution_minutes // source_resolution_minutes
    frame.index = frame.index.floor(f"{resolution_minutes}min")
    frame.index.name = "timestamp"
    counts = frame.groupby(level=0).size()
    complete = (
        counts.index
        if missing_candles_are_zero
        else counts[counts == expected_rows].index
    )
    complete = complete[
        complete + pd.Timedelta(minutes=resolution_minutes) <= timestamp_to
    ]
    frame = frame[frame.index.isin(complete)]
    if frame.empty:
        return data_frame.iloc[0:0].copy()
    aggregations = {
        "open": lambda values: values.iloc[0],
        "high": "max",
        "low": "min",
        "close": lambda values: values.iloc[-1],
    }
    for column in ("volume", "notional"):
        if column in frame.columns:
            aggregations[column] = "sum"
    groups = frame.groupby(level=0, sort=True)
    grouped = groups.agg(aggregations)
    for column in ("high", "low", "volume", "notional"):
        if column in grouped:
            grouped[column] = grouped[column].where(
                groups[column].count() == groups.size()
            )
    grouped = grouped.reset_index()
    return candles_to_data_frame(
        timestamp_from,
        timestamp_to,
        grouped.to_dict("records"),
        reverse=False,
    )


def _infer_resolution_minutes(index: pd.DatetimeIndex) -> int | None:
    """Infer source candle spacing from timestamps."""
    timestamps = pd.Series(pd.DatetimeIndex(index).sort_values().unique())
    if len(timestamps) < 2:
        return None
    diff = timestamps.diff().dropna()
    positive = diff[diff > pd.Timedelta(0)]
    if positive.empty:
        return None
    return int(positive.min().total_seconds() // 60)


def validation_minutes(frame: DataFrame) -> DataFrame:
    """Sum validation quantities and counts without scanning a day for each minute."""
    if frame.empty:
        return DataFrame()
    minutes = frame.timestamp.dt.floor("min")
    groups = frame.groupby(minutes)
    if has_column_group(frame, TOTAL_FIELDS):
        return (
            groups[["totalVolume", "totalNotional", "totalTicks"]]
            .sum()
            .rename(
                columns={
                    "totalVolume": "volume",
                    "totalNotional": "notional",
                    "totalTicks": "ticks",
                }
            )
        )
    totals = groups[["volume", "notional"]].sum()
    totals["ticks"] = (
        frame.ticks.fillna(1).groupby(minutes).sum()
        if "ticks" in frame
        else groups.size()
    )
    return totals


def conflicting_tick_minutes(totals: list[DataFrame]) -> set[datetime]:
    """Compare per-minute fill counts even when the venue omits its own count."""
    if len(totals) < 2:
        return set()
    empty = pd.Series(dtype=int)
    first = totals[0].get("ticks", empty)
    conflicts = set()
    for frame in totals[1:]:
        # Merging stored and fresh trades can represent the same count as
        # either 1 or 1.0. Compare values aligned by minute, ignoring dtype.
        mismatch = first.ne(frame.get("ticks", empty))
        conflicts.update(mismatch.index[mismatch])
    return conflicts


def candle_trades(frame: DataFrame) -> DataFrame:
    """Exclude records with zero base and quote amounts before sampling candles."""
    if frame.empty or "price" not in frame:
        return frame
    zero = zero_quantity_rows(frame)
    return frame.loc[~zero] if zero.any() else frame


def aggregate_candles(
    data_frame: DataFrame,
    timestamp_from: datetime,
    timestamp_to: datetime,
    window: str = "1min",
    as_data_frame: bool = True,
    min_volume_exponent: int | None = None,
    min_notional_exponent: int | None = None,
) -> DataFrame | list[dict]:
    """Return one candle per nonempty window, indexed by its opening time.

    Empty windows contribute no rows. Set as_data_frame=False to receive
    a list of records with the timestamp in each record.
    """
    data_frame = candle_trades(data_frame)
    data = []
    for ts_from, ts_to in iter_window(timestamp_from, timestamp_to, window):
        df = filter_by_timestamp(data_frame, ts_from, ts_to)
        if len(df):
            candle = summarize_trades(
                df,
                timestamp=ts_from,
                min_volume_exponent=min_volume_exponent,
                min_notional_exponent=min_notional_exponent,
            )
            data.append(candle)
    if as_data_frame:
        df = DataFrame(data)
        if len(df):
            df.set_index("timestamp", inplace=True)
        return df
    else:
        return data


def aggregate_candle(
    data_frame: DataFrame,
    timestamp: datetime | None = None,
    min_volume_exponent: int | None = None,
    min_notional_exponent: int | None = None,
    volume_brackets: list | None = None,
) -> dict | None:
    """Return the candle for executed trades, or None for a quiet interval."""
    trades = candle_trades(data_frame)
    if trades.empty:
        parse_volume_brackets(volume_brackets)
        return None
    return summarize_trades(
        trades, timestamp, min_volume_exponent, min_notional_exponent, volume_brackets
    )


def summarize_trades(
    data_frame: DataFrame,
    timestamp: datetime | None = None,
    min_volume_exponent: int | None = None,
    min_notional_exponent: int | None = None,
    volume_brackets: list | None = None,
) -> dict:
    """Summarize every supplied row. Trade storage needs all venue observations."""
    ts = timestamp if timestamp else data_frame.iloc[0].timestamp
    data = {"timestamp": ts}
    data.update(_aggregate_ohlc(data_frame))
    data.update(
        _aggregate_totals(
            data_frame,
            min_volume_exponent,
            min_notional_exponent,
        )
    )
    bounds = parse_volume_brackets(volume_brackets)
    if bounds:
        data["volumeBrackets"] = aggregate_volume_brackets(data_frame, bounds, data)
    return data


def trade_partition_summary(frame: DataFrame, *, compacted: bool) -> dict:
    """Keep the full coverage summary and track ticks excluded from candles."""
    exponent = 1 if compacted else None
    summary = summarize_trades(
        frame, min_volume_exponent=exponent, min_notional_exponent=exponent
    )
    data = {"candle": summary}
    zero_ticks = int(zero_quantity_rows(frame).sum())
    if zero_ticks:
        data["zero_ticks"] = zero_ticks
    return data


def _aggregate_ohlc(df: DataFrame) -> dict:
    """Use stored extrema when a row represents more than its closing price."""
    if "price" in df.columns:
        return {
            "open": df.iloc[0].price,
            "high": df.high.max() if "high" in df.columns else df.price.max(),
            "low": df.low.min() if "low" in df.columns else df.price.min(),
            "close": df.iloc[-1].price,
        }
    return {
        "open": df.iloc[0].open,
        "high": df.high.max(),
        "low": df.low.min(),
        "close": df.iloc[-1].close,
    }


def _aggregate_totals(
    df: DataFrame,
    min_volume_exponent: int | None = None,
    min_notional_exponent: int | None = None,
) -> dict:
    """Use all six totals together so filtered trades still count toward the candle."""
    data = {}
    if has_column_group(df, TOTAL_FIELDS):
        data["volume"] = df.totalVolume.sum()
        data["buyVolume"] = df.totalBuyVolume.sum()
        data["notional"] = df.totalNotional.sum()
        data["buyNotional"] = df.totalBuyNotional.sum()
        data["ticks"] = int(df.totalTicks.sum())
        data["buyTicks"] = int(df.totalBuyTicks.sum())
    else:
        is_buy = df.tickRule == 1
        data["volume"] = df.volume.sum()
        data["buyVolume"] = df.loc[is_buy, "volume"].sum()
        data["notional"] = df.notional.sum()
        data["buyNotional"] = df.loc[is_buy, "notional"].sum()
        if "ticks" in df.columns:
            ticks = df.ticks.fillna(1)
            data["ticks"] = int(ticks.sum())
            data["buyTicks"] = int(ticks.loc[is_buy].sum())
        else:
            data["ticks"] = len(df)
            data["buyTicks"] = int(is_buy.sum())
    if min_volume_exponent is not None:
        data["roundVolume"] = ZERO
        data["roundBuyVolume"] = ZERO
        data["roundVolumeSumNotional"] = ZERO
        data["roundBuyVolumeSumNotional"] = ZERO
    if min_notional_exponent is not None:
        data["roundNotional"] = ZERO
        data["roundBuyNotional"] = ZERO
        data["roundNotionalSumVolume"] = ZERO
        data["roundBuyNotionalSumVolume"] = ZERO
    if min_volume_exponent is not None or min_notional_exponent is not None:
        for row in df.itertuples(index=False):
            if min_volume_exponent is not None and is_round_volume(
                row.volume, min_volume_exponent
            ):
                data["roundVolume"] += row.volume
                data["roundVolumeSumNotional"] += row.notional
                if row.tickRule == 1:
                    data["roundBuyVolume"] += row.volume
                    data["roundBuyVolumeSumNotional"] += row.notional
            if min_notional_exponent is not None and is_round_notional(
                row.notional, min_notional_exponent
            ):
                data["roundNotional"] += row.notional
                data["roundNotionalSumVolume"] += row.volume
                if row.tickRule == 1:
                    data["roundBuyNotional"] += row.notional
                    data["roundBuyNotionalSumVolume"] += row.volume
    return data


def is_round_volume(
    volume: int | Decimal, min_volume_exponent: int, base_unit: int = 1000
) -> bool:
    """Whether volume matches the configured round-dollar threshold."""
    if not volume or volume % 1 != 0:
        return False
    required_unit = base_unit * (10 ** (min_volume_exponent - 1))
    return int(volume) % required_unit == 0


def is_round_notional(notional: Decimal, min_notional_exponent: int) -> bool:
    """Whether notional matches the configured round-size threshold."""
    if not notional:
        return False
    required_unit = Decimal("0.1") * (Decimal(10) ** (min_notional_exponent - 1))
    return notional % required_unit == 0


def _zero_trade_quantities(candles: DataFrame) -> bool | None:
    columns = [key for key in ("notional", "volume") if key in candles]
    if not columns or not len(candles):
        return None
    quantities = candles[columns]
    observed = quantities.notna()
    if (observed & quantities.ne(0)).any().any():
        return False
    return True if observed.any(axis=1).all() else None


def has_zero_trade_candle(
    exchange: str,
    candles: DataFrame,
    timestamp_from: datetime,
    timestamp_to: datetime,
) -> bool:
    """Check whether venue data establishes a quiet interval.

    Only Bitfinex treats a missing candle as zero activity. Phoenix requires
    a trade count because fills can have zero base and quote quantities.
    """
    missing_candle_is_zero = exchange == Exchange.BITFINEX
    if not len(candles):
        return missing_candle_is_zero
    candle = filter_by_timestamp(candles, timestamp_from, timestamp_to)
    if not len(candle):
        return missing_candle_is_zero
    if exchange == Exchange.PHOENIX and (
        "trades" not in candle or candle["trades"].isna().any()
    ):
        return False
    if "trades" in candle:
        counts = candle["trades"]
        if counts.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            return False
        if counts.fillna(0).ne(0).any():
            return False
    return _zero_trade_quantities(candle) is True


class CandleValidation(NamedTuple):
    ok: bool | None
    primary_quantity: str
    ticks_mismatch: bool = False


def observed_quantity_field(primary, candle):
    """Use quote volume when the venue leaves the preferred quantity blank."""
    if candle is not None and "volume" in candle and pd.isna(candle[primary]):
        return "volume"
    return primary


def _reported_counts_match(aggregated, reference):
    if "trades" not in reference:
        return True
    counts = reference.trades.dropna()
    if counts.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        return None
    actual = aggregated.get("ticks", pd.Series(dtype=int)).reindex(
        counts.index, fill_value=0
    )
    return bool(actual.eq(counts).all())


def validate_aggregated_candles(
    aggregated_candles: DataFrame,
    exchange_candles: DataFrame,
    *,
    missing_candles_are_zero: bool = False,
) -> bool | None:
    """Return the collection verdict for the supplied candles."""
    return compare_aggregated_candles(
        aggregated_candles,
        exchange_candles,
        missing_candles_are_zero=missing_candles_are_zero,
    ).ok


def compare_aggregated_candles(
    aggregated_candles: DataFrame,
    exchange_candles: DataFrame,
    *,
    missing_candles_are_zero: bool = False,
    volume_only: bool = False,
) -> CandleValidation:
    """Compare collected quantities and optional venue-reported trade counts.

    Hyperliquid's ``n`` and Phoenix's ``tradeCount`` are examples mapped to
    ``trades``. Without that column, only quantities are checked; individual
    missing counts are ignored. Boolean counts mean verification is unavailable
    (``None``), since Python would otherwise treat them as zero or one.
    """
    primary = (
        "volume" if volume_only or "notional" not in exchange_candles else "notional"
    )
    if not len(exchange_candles):
        ok = True if missing_candles_are_zero and not len(aggregated_candles) else None
        return CandleValidation(ok, primary)
    quantities = exchange_candles[["volume"]] if volume_only else exchange_candles
    if primary not in quantities:
        raise NotImplementedError

    counts_match = _reported_counts_match(aggregated_candles, exchange_candles)
    if not volume_only and counts_match is not True:
        return CandleValidation(
            counts_match, primary, ticks_mismatch=counts_match is False
        )

    ok = None
    if len(aggregated_candles):
        missing_exchange_rows = False
        has_false = False
        for row in aggregated_candles.itertuples():
            timestamp = row.Index
            try:
                candle = quantities.loc[timestamp]
            except KeyError:
                missing_exchange_rows = True
            else:
                quantity = observed_quantity_field(primary, candle)
                value = candle[quantity]
                if pd.isna(value):
                    missing_exchange_rows = True
                    continue
                if isinstance(value, int):
                    value = Decimal(value)
                if not is_decimal_close(getattr(row, quantity), value):
                    has_false = True
        if has_false:
            ok = False
        elif missing_exchange_rows:
            ok = None
        else:
            ok = True
    else:
        ok = _zero_trade_quantities(quantities)

    if ok in (True, None):
        missing = quantities.index.difference(aggregated_candles.index)
        if len(missing):
            empty = _zero_trade_quantities(quantities.loc[missing])
            if empty is not True:
                ok = empty

    return CandleValidation(ok, primary, ticks_mismatch=counts_match is False)
