from datetime import datetime
from decimal import Decimal

import pandas as pd
from pandas import DataFrame

from quant_tick.lib import (
    candles_to_data_frame,
    get_current_time,
    get_overlapping_opens,
    iter_missing,
    parse_datetime,
    parse_fixed_resolution_minutes,
)

from ..quicknode.api import available, history_start
from ..quicknode.candles import quicknode_candles
from .api import normalize_coin, post_hyperliquid_info, to_millis
from .constants import CANDLE_MAX_RESULTS, INTERVAL_MILLIS, INTERVALS


def get_hyperliquid_interval(resolution: str | int | None) -> str:
    if resolution is None:
        return "1m"
    raw = str(resolution).strip()
    if raw in INTERVALS:
        return INTERVALS[raw]
    minutes = parse_fixed_resolution_minutes(resolution)
    interval = f"{minutes}m"
    if interval in INTERVALS:
        return INTERVALS[interval]
    if minutes % 1440 == 0:
        interval = f"{minutes // 1440}d"
    elif minutes % 60 == 0:
        interval = f"{minutes // 60}h"
    if interval in INTERVALS:
        return INTERVALS[interval]
    raise ValueError(f"Unsupported Hyperliquid resolution: {resolution}")


def get_hyperliquid_frequency(interval: str) -> int:
    interval = get_hyperliquid_interval(interval)
    return int(INTERVAL_MILLIS[interval] // 60_000)


def get_hyperliquid_candle_response(
    api_symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> list[dict]:
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": normalize_coin(api_symbol),
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
        },
    }
    return post_hyperliquid_info(payload)


def hyperliquid_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    resolution: str | int | None = "1m",
    *,
    allow_quicknode: bool = True,
) -> DataFrame:
    """Prefer native bars, filling absent completed intervals from QuickNode.

    Provider errors propagate; they are not evidence of absent history.
    Completed native observations win overlaps, including a returned predecessor
    that opens before the request. An unfinished native close is retained as a
    refresh deadline on its fallback. Coverage bounds record actual availability
    and completion; requesting future history cannot certify it as fetched.
    """
    frame = native_hyperliquid_candles(
        api_symbol, timestamp_from, timestamp_to, resolution
    )
    frame.attrs["candle_sources"] = {at: "native" for at in frame.index}
    if not allow_quicknode:
        return frame
    return fill_quicknode_candles(
        api_symbol, timestamp_from, timestamp_to, frame, resolution
    )


def fill_quicknode_candles(
    api_symbol, timestamp_from, timestamp_to, frame, resolution="1m", *, fetch=None
):
    interval = get_hyperliquid_interval(resolution)
    if not available() or interval in ("3d", "1w", "1M"):
        return frame
    frequency = get_hyperliquid_frequency(interval)
    duration = pd.Timedelta(minutes=frequency)
    start = parse_datetime(timestamp_from).ceil(f"{frequency}min")
    completed_until = min(
        parse_datetime(timestamp_to),
        parse_datetime(get_current_time()),
        parse_datetime(frame.attrs.get("coverage_end", timestamp_to)),
    )
    end = completed_until.floor(f"{frequency}min")
    # An unfinished native bar cannot replace a completed fallback interval.
    if not frame.empty:
        closes = frame.attrs.get("native_closes", {})
        complete = [
            closes.get(at, at + duration) <= completed_until for at in frame.index
        ]
        if not all(complete):
            frame = frame.loc[complete]
    frames = [frame] if not frame.empty else []
    sources = {at: "native" for at in frame.index}
    coverage_start = frame.attrs.get("coverage_start", timestamp_from)
    # A shifted native interval overlaps two aligned fallback buckets.
    native = [*frame.index, *frame.attrs.get("native_overlaps", [])]
    closes = frame.attrs.get("native_closes", {})
    occupied = pd.DatetimeIndex(
        [
            bucket
            for at in native
            for bucket in get_overlapping_opens(
                at, closes.get(at, at + duration), frequency
            )
        ]
    )
    for fetch_from, fetch_to in iter_missing(
        start,
        end,
        occupied,
        value=duration,
        timestamps=pd.date_range(start, end, freq=duration),
    ):
        first = history_start()
        if first is None:
            break
        fetch_from = max(fetch_from, parse_datetime(first).ceil(f"{frequency}min"))
        if fetch_from >= fetch_to:
            continue
        fallback = (
            quicknode_candles(
                normalize_coin(api_symbol), fetch_from, fetch_to, resolution=frequency
            )
            if fetch is None
            else fetch(normalize_coin(api_symbol), fetch_from, fetch_to)
        )
        coverage_start = min(coverage_start, fetch_from)
        if fallback.empty:
            continue
        fallback = fallback.loc[
            (fallback.index >= fetch_from)
            & (fallback.index < fetch_to)
            & ~fallback.index.isin(occupied)
        ]
        if not fallback.empty:
            frames.append(fallback)
            sources.update({at: "quicknode" for at in fallback.index})
    # Each provider is ordered; interleave their disjoint intervals chronologically.
    result = (
        pd.concat(frames).sort_index()
        if len(frames) > 1
        else frames[0]
        if frames
        else frame
    )
    result.attrs.update(frame.attrs)
    result.attrs["coverage_start"] = coverage_start
    result.attrs["coverage_end"] = completed_until
    result.attrs["candle_sources"] = sources
    return result


def _native_retention_start(interval_ms):
    # The current, unfinished candle occupies one of the venue's 5,000 slots.
    start = to_millis(get_current_time()) - interval_ms * (CANDLE_MAX_RESULTS - 1)
    return start - start % interval_ms


def hyperliquid_candle_end(timestamp):
    return min(parse_datetime(timestamp), parse_datetime(get_current_time()))


def _native_close(item, interval):
    """Convert the native inclusive millisecond close to an exclusive boundary."""
    if "T" in item:
        if isinstance(item["T"], bool):
            raise TypeError("Hyperliquid candle closing timestamp must be numeric")
        return int(item["T"]) + 1
    opening = pd.Timestamp(int(item["t"]), unit="ms", tz="UTC")
    return to_millis(
        opening
        + (
            pd.DateOffset(months=1)
            if interval == "1M"
            else pd.Timedelta(milliseconds=INTERVAL_MILLIS[interval])
        )
    )


def _trade_count(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("Hyperliquid trade count must be numeric, not Boolean")
    number = Decimal(str(value))
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError("Hyperliquid trade count must be an integer")
    return int(number)


def native_hyperliquid_candles(
    api_symbol, timestamp_from, timestamp_to, resolution="1m"
):
    """Fetch retained native bars, using reported closes for completion and paging."""
    interval = get_hyperliquid_interval(resolution)
    interval_ms = INTERVAL_MILLIS[interval]
    timestamp_from = parse_datetime(timestamp_from)
    timestamp_to = hyperliquid_candle_end(timestamp_to)
    start_ms = to_millis(timestamp_from)
    end_ms = to_millis(timestamp_to)
    if interval != "1M":
        # Request one boundary bar as overlap, but do not infer that its absence
        # is authoritative: retention includes the currently open candle.
        start_ms = max(start_ms, _native_retention_start(interval_ms) - interval_ms)
    cursor = start_ms
    chunk_ms = interval_ms * CANDLE_MAX_RESULTS
    rows = []
    while cursor < end_ms:
        chunk_end = min(cursor + chunk_ms, end_ms)
        data = get_hyperliquid_candle_response(
            api_symbol,
            interval,
            cursor,
            chunk_end,
        )
        if not isinstance(data, list):
            raise TypeError("Hyperliquid candles must be a list")
        for item in data:
            if not isinstance(item, dict):
                raise TypeError("Hyperliquid candle must be an object")
            if isinstance(item["t"], bool):
                raise TypeError(
                    "Hyperliquid candle timestamp must be numeric, not Boolean"
                )
            if item.get("s", normalize_coin(api_symbol)) != normalize_coin(api_symbol):
                raise ValueError("Hyperliquid candles returned an unexpected market")
            if item.get("i", interval) != interval:
                raise ValueError("Hyperliquid candles returned an unexpected interval")
            opening = int(item["t"])
            closing = _native_close(item, interval)
            if opening > chunk_end or closing <= cursor:
                raise ValueError(
                    "Hyperliquid candle response exceeds its requested window"
                )
        if not data:
            cursor = chunk_end
            continue
        rows.extend(data)
        cursor = max(_native_close(item, interval) for item in data)

    coverage_start = start_ms
    if interval != "1M":
        coverage_start = max(coverage_start, _native_retention_start(interval_ms))
    if not rows:
        empty = DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "notional"]
        ).set_index("timestamp")
        empty.attrs["coverage_start"] = pd.Timestamp(
            coverage_start, unit="ms", tz="UTC"
        )
        empty.attrs["native_coverage_start"] = empty.attrs["coverage_start"]
        empty.attrs["coverage_end"] = timestamp_to
        return empty

    df = DataFrame(
        {
            "timestamp": pd.to_datetime(
                [int(item["t"]) for item in rows],
                unit="ms",
                utc=True,
            ),
            "open": [Decimal(str(item["o"])) for item in rows],
            "high": [Decimal(str(item["h"])) for item in rows],
            "low": [Decimal(str(item["l"])) for item in rows],
            "close": [Decimal(str(item["c"])) for item in rows],
            "notional": [Decimal(str(item["v"])) for item in rows],
            "trades": [_trade_count(item.get("n")) for item in rows],
        }
    )
    closes = pd.Series(
        pd.to_datetime(
            [_native_close(item, interval) for item in rows], unit="ms", utc=True
        )
    )
    complete = closes <= timestamp_to
    frame = candles_to_data_frame(
        timestamp_from,
        timestamp_to,
        df.loc[complete].to_dict("records"),
        reverse=False,
    )
    frame.attrs["coverage_start"] = pd.Timestamp(coverage_start, unit="ms", tz="UTC")
    frame.attrs["native_coverage_start"] = frame.attrs["coverage_start"]
    frame.attrs["coverage_end"] = timestamp_to
    frame.attrs["native_closes"] = dict(
        zip(df.timestamp[complete], closes[complete], strict=True)
    )
    frame.attrs["native_overlaps"] = list(
        df.timestamp[
            complete & (df.timestamp < timestamp_from) & (closes > timestamp_from)
        ]
    )
    pending = {}
    if interval != "1M":
        step = pd.Timedelta(milliseconds=interval_ms)
        for opening, closing in zip(
            df.timestamp[~complete], closes[~complete], strict=True
        ):
            for bucket in {opening.floor(step), opening.ceil(step)}:
                pending[bucket] = min(closing, pending.get(bucket, closing))
    frame.attrs["native_pending_until"] = pending
    return frame
