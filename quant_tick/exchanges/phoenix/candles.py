from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd
from pandas import DataFrame

from quant_tick.constants import Exchange
from quant_tick.lib import (
    candles_to_data_frame,
    get_complete_interval_end,
    iter_chunks,
    parse_fixed_resolution_minutes,
    parse_trade_count,
    resample_candles,
)

from .api import get_phoenix_response, to_millis
from .constants import CANDLE_MAX_RESULTS, CANDLE_RESOLUTIONS_BY_MINUTES
from .markets import market_key


def phoenix_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    resolution: str | int | None = "1m",
) -> DataFrame:
    """Fetch completed exchange candles, retaining quote/base and mark-price units.

    Phoenix can pad empty buckets before its first trade; bound backfills with
    Symbol.date_from.
    """
    symbol = market_key(api_symbol)
    target = parse_fixed_resolution_minutes(resolution)
    source = max(
        minutes for minutes in CANDLE_RESOLUTIONS_BY_MINUTES if target % minutes == 0
    )
    interval = pd.Timedelta(minutes=source)
    timeframe = CANDLE_RESOLUTIONS_BY_MINUTES[source]
    fields = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volumeQuote",
        "notional": "volume",
        "mark_open": "markOpen",
        "mark_high": "markHigh",
        "mark_low": "markLow",
        "mark_close": "markClose",
    }
    rows = []
    # Phoenix counts partial buckets toward its limit. Align pages while
    # retaining the original bounds for shifted native opens.
    first_bucket = get_complete_interval_end(timestamp_from, source)
    for page_start, end in iter_chunks(
        first_bucket, timestamp_to, value=interval * (CANDLE_MAX_RESULTS - 1)
    ):
        start = max(page_start, timestamp_from)
        if start >= end:
            break
        # The first candle on a page lacks the prior close for its OHLC.
        request_start = page_start - interval
        data = get_phoenix_response(
            f"/v1/candles/{symbol}",
            {
                "timeframe": timeframe,
                "startTime": to_millis(request_start),
                "endTime": to_millis(end) - 1,
                "enableExternalSource": "false",
            },
        )
        if not isinstance(data, list):
            raise TypeError("Phoenix candles must be a list")
        for candle in data:
            if isinstance(candle["time"], bool):
                raise TypeError("Phoenix candle timestamp must be numeric, not Boolean")
            timestamp = datetime.fromtimestamp(candle["time"] / 1000, tz=UTC)
            if timestamp >= end or timestamp + interval <= request_start:
                raise ValueError("Phoenix candle response exceeds its requested window")
            if not start <= timestamp < end or timestamp + interval > timestamp_to:
                continue
            if candle.get("externalSource"):
                raise ValueError("Phoenix returned an external-source candle")
            rows.append(
                {
                    "timestamp": timestamp,
                    **{
                        name: Decimal(str(candle[key]))
                        if candle.get(key) is not None
                        else None
                        for name, key in fields.items()
                    },
                    "trades": parse_trade_count(
                        candle.get("tradeCount"), venue="Phoenix"
                    ),
                }
            )
    if not rows:
        return DataFrame(columns=["timestamp", *fields, "trades"]).set_index(
            "timestamp"
        )
    frame = DataFrame(rows)
    frame["trades"] = pd.Series([row["trades"] for row in rows], dtype=object)
    frame = candles_to_data_frame(
        timestamp_from,
        timestamp_to,
        frame,
        reverse=False,
        source=(Exchange.PHOENIX, api_symbol, timeframe),
    )
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Phoenix candle timestamps are not strictly increasing")
    if source == target:
        return frame
    kwargs = {
        "timestamp_from": timestamp_from,
        "timestamp_to": timestamp_to,
        "resolution_minutes": target,
        "source_resolution_minutes": source,
    }
    result = resample_candles(frame, **kwargs)
    mark_columns = {f"mark_{name}": name for name in ("open", "high", "low", "close")}
    marks = resample_candles(
        frame[list(mark_columns)].rename(columns=mark_columns), **kwargs
    )
    result[list(mark_columns)] = marks.add_prefix("mark_")
    result["trades"] = (
        frame["trades"]
        .groupby(frame.index.floor(f"{target}min"))
        .sum(min_count=target // source)
        .reindex(result.index)
    )
    return result
