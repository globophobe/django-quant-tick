import datetime

import pandas as pd
from pandas import DataFrame

from quant_tick.constants import ZERO

from .calendar import iter_once, iter_window
from .dataframe import has_column_group, is_decimal_close

TOTAL_FIELDS = (
    "totalBuyVolume",
    "totalVolume",
    "totalBuyNotional",
    "totalNotional",
    "totalBuyTicks",
    "totalTicks",
)


def aggregate_trades(data_frame: DataFrame) -> DataFrame:
    """Combine consecutive trades with matching timestamps, nanoseconds and sides.

    When present, the symbol must also match. Each group keeps the first
    trade ID and last price, sums both quantities and counts the input rows.
    Keep zero-size observations separate for validation. They neither update
    nor interrupt a group of executions.
    """
    if not len(data_frame):
        return pd.DataFrame([])

    has_symbol = "symbol" in data_frame.columns
    samples = []
    execution = None
    for row in data_frame.itertuples(index=False):
        symbol = row.symbol if has_symbol else None
        zero = row.volume == 0 and row.notional == 0
        if (
            not zero
            and execution is not None
            and row.timestamp == execution["timestamp"]
            and row.nanoseconds == execution["nanoseconds"]
            and row.tickRule == execution["tickRule"]
            and symbol == execution.get("symbol")
        ):
            execution["price"] = row.price
            execution["volume"] += row.volume
            execution["notional"] += row.notional
            execution["ticks"] += 1
            continue

        data = {
            "uid": row.uid,
            "timestamp": row.timestamp,
            "nanoseconds": row.nanoseconds,
            "price": row.price,
            "volume": row.volume,
            "notional": row.notional,
            "ticks": 1,
            "tickRule": row.tickRule,
        }
        if has_symbol:
            data["symbol"] = symbol
        samples.append(data)
        if not zero:
            execution = data

    aggregated = pd.DataFrame(samples)
    is_close = is_decimal_close(data_frame.volume.sum(), aggregated.volume.sum())
    assert is_close, "Volume is not equal."
    return aggregated


def filter_by_timestamp(
    data_frame: DataFrame,
    timestamp_from: datetime,
    timestamp_to: datetime,
    inclusive: bool = False,
) -> DataFrame:
    """Select [timestamp_from, timestamp_to). Pass inclusive=True for both ends."""
    if len(data_frame):
        attr = (
            "index" if isinstance(data_frame.index, pd.DatetimeIndex) else "timestamp"
        )
        a = getattr(data_frame, attr)
        lower_bound = a >= timestamp_from
        if inclusive:
            upper_bound = a <= timestamp_to
        else:
            upper_bound = a < timestamp_to
        return data_frame[lower_bound & upper_bound]
    else:
        return pd.DataFrame([])


def volume_filter_with_time_window(
    data_frame: DataFrame, min_volume: int = 1000, window: str = "1min"
) -> DataFrame:
    """Close a group at each trade that meets the quote-volume threshold.

    Totals include the smaller trades since the last group. Flush any
    remaining trades at the window end, even if none met the threshold.
    Keep zero-size observations out of group totals and prices.
    """
    samples = []
    if len(data_frame):
        timestamp_from = data_frame.iloc[0].timestamp
        # The exclusive end must include the minute of the last trade.
        timestamp_to = data_frame.iloc[-1].timestamp + pd.Timedelta("1min")
        if window:
            iterator = iter_window(timestamp_from, timestamp_to, window)
        else:
            iterator = iter_once(timestamp_from, timestamp_to)
        for ts_from, ts_to in iterator:
            df = filter_by_timestamp(data_frame, ts_from, ts_to)
            if len(df):
                samples.extend(_filter_window(df.reset_index(drop=True), min_volume))
    return pd.DataFrame(samples)


def _filter_window(df, min_volume):
    """Emit each group at its last source row, preserving ties in venue order."""
    zero = zero_quantity_rows(df)
    groups = {}
    if zero.any():
        for index in df.index[zero]:
            groups[index] = volume_filter(df.iloc[index : index + 1])
        df = df.loc[~zero]
    start = 0
    for index, volume in enumerate(df.volume):
        if not min_volume or volume >= min_volume:
            groups[df.index[index]] = volume_filter(
                df.iloc[start : index + 1], is_min_volume=True
            )
            start = index + 1
    if start < len(df):
        groups[df.index[-1]] = volume_filter(df.iloc[start:])
    return [groups[i] for i in sorted(groups)]


def zero_quantity_rows(df: DataFrame) -> pd.Series:
    """Identify single zero-size observations in any stored representation.

    Several signed trades can net to zero. The writers keep individual
    zero-size fills separate so only a single tick can be excluded.
    """
    if has_column_group(df, TOTAL_FIELDS):
        return df.totalVolume.eq(0) & df.totalNotional.eq(0) & df.totalTicks.eq(1)
    zero = df.volume.eq(0) & df.notional.eq(0)
    if "ticks" in df:
        zero &= df.ticks.fillna(1).eq(1)
    return zero


def volume_filter(df: DataFrame, is_min_volume: bool = False) -> dict:
    """Summarize one group, keeping the last price and the full group totals.

    Only a trade that met the threshold contributes individual quantities,
    direction and tick count. A trailing group leaves those fields empty.
    """
    last_row = df.iloc[-1]
    data = {
        "uid": last_row.uid,
        "timestamp": last_row.timestamp,
        "nanoseconds": last_row.nanoseconds,
    }
    if is_min_volume:
        data.update(
            {
                "price": last_row.price,
                "volume": last_row.volume,
                "notional": last_row.notional,
                "tickRule": last_row.tickRule,
                "ticks": last_row.ticks,
            }
        )
    else:
        data.update(
            {
                "price": last_row.price,
                "volume": None,
                "notional": None,
                "tickRule": None,
                "ticks": None,
            }
        )
    if has_column_group(df, TOTAL_FIELDS):
        data.update(
            {
                "high": df.high.max(),
                "low": df.low.min(),
                "totalBuyVolume": df.totalBuyVolume.sum() or ZERO,
                "totalVolume": df.totalVolume.sum() or ZERO,
                "totalBuyNotional": df.totalBuyNotional.sum() or ZERO,
                "totalNotional": df.totalNotional.sum() or ZERO,
                "totalBuyTicks": int(df.totalBuyTicks.sum()),
                "totalTicks": int(df.totalTicks.sum()),
            }
        )
    else:
        is_buy = df.tickRule == 1
        data.update(
            {
                "high": df.price.max(),
                "low": df.price.min(),
                "totalBuyVolume": df.loc[is_buy, "volume"].sum() or ZERO,
                "totalVolume": df.volume.sum() or ZERO,
                "totalBuyNotional": df.loc[is_buy, "notional"].sum() or ZERO,
                "totalNotional": df.notional.sum() or ZERO,
                "totalBuyTicks": df.loc[is_buy, "ticks"].sum(),
                "totalTicks": df.ticks.sum(),
            }
        )
    return data
