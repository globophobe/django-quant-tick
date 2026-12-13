from datetime import datetime
from decimal import Decimal
from functools import partial
from itertools import pairwise

from pandas import DataFrame, isna

from quant_tick.constants import Exchange, SymbolType
from quant_tick.controllers import iter_api
from quant_tick.lib import (
    candles_to_data_frame,
    get_interval_inclusive_end,
    parse_datetime,
    parse_fixed_resolution_minutes,
    parse_trade_count,
)

from .api import format_binance_api_timestamp, get_binance_api_response
from .constants import (
    CANDLE_MAX_RESULTS,
    FUTURES_API_URL,
    MIN_ELAPSED_PER_REQUEST,
    SPOT_API_URL,
)

BINANCE_INTERVALS_BY_MINUTES = {
    1: "1m",
    3: "3m",
    5: "5m",
    15: "15m",
    30: "30m",
    60: "1h",
    120: "2h",
    240: "4h",
    360: "6h",
    480: "8h",
    720: "12h",
    1440: "1d",
    4320: "3d",
    10080: "1w",
}

BINANCE_SUPPORTED_INTERVALS = set(BINANCE_INTERVALS_BY_MINUTES.values()) | {
    "1s",
    "1M",
}


def parse_binance_candle_resolution(value: str | int | None) -> int:
    """Parse a Binance candle resolution into whole minutes."""
    return parse_fixed_resolution_minutes(value)


def get_binance_interval(resolution: str | int | None) -> str:
    """Map requested resolution to a supported Binance interval."""
    if isinstance(resolution, str):
        raw = resolution.strip()
        if raw in BINANCE_SUPPORTED_INTERVALS:
            return raw
    minutes = parse_binance_candle_resolution(resolution)
    try:
        return BINANCE_INTERVALS_BY_MINUTES[minutes]
    except KeyError as exc:
        raise ValueError(
            f"unsupported Binance candle resolution: {resolution}"
        ) from exc


def get_binance_candle_url(
    url: str, timestamp_from: datetime, pagination_id: int
) -> str:
    if pagination_id:
        return url + f"&endTime={pagination_id}"
    return url


def get_binance_candle_pagination_id(
    timestamp: datetime,
    last_data: list | None = None,
    data: list | None = None,
) -> int:
    return format_binance_api_timestamp(timestamp) - 1


def get_binance_candle_timestamp(candle: list) -> datetime:
    timestamp = parse_datetime(candle[0], unit="ms")
    if isna(timestamp):
        raise ValueError("Binance candle timestamp is missing")
    return timestamp


def get_binance_candle_api_url(symbol_type: str) -> str:
    if symbol_type == SymbolType.PERPETUAL:
        return FUTURES_API_URL
    return SPOT_API_URL


def fetch_binance_format_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    *,
    interval: str,
    symbol_type: str = SymbolType.SPOT,
    limit: int = CANDLE_MAX_RESULTS,
    log_format: str | None = None,
    get_response=None,
) -> DataFrame:
    """Fetch Binance-format candles with the supplied or default Binance requester."""
    api_url = get_binance_candle_api_url(symbol_type)
    url = f"{api_url}/klines?symbol={api_symbol}&interval={interval}&limit={limit}"
    ts_to = get_interval_inclusive_end(timestamp_from, timestamp_to, interval)
    requester = get_response or partial(
        get_binance_api_response, get_binance_candle_url
    )

    def get_page(url, *, timestamp_from, pagination_id):
        page = requester(
            url, timestamp_from=timestamp_from, pagination_id=pagination_id
        )
        if not isinstance(page, list) or any(
            not isinstance(row, (list, tuple)) or not row for row in page
        ):
            raise ValueError("Malformed Binance candle page")
        cutoff = parse_datetime(pagination_id, unit="ms")
        timestamps = [get_binance_candle_timestamp(row) for row in page]
        if any(at > cutoff for at in timestamps):
            raise ValueError("Binance candle page exceeds its requested cutoff")
        if any(later >= earlier for earlier, later in pairwise(timestamps)):
            raise ValueError("Binance candle page is not ordered newest first")
        if any(
            len(row) < 6
            for row, at in zip(page, timestamps, strict=True)
            if at >= timestamp_from
        ):
            raise ValueError("Malformed Binance candle page")
        return page

    results, _, _ = iter_api(
        url,
        get_binance_candle_pagination_id,
        get_binance_candle_timestamp,
        get_page,
        limit,
        MIN_ELAPSED_PER_REQUEST,
        timestamp_from=timestamp_from,
        pagination_id=format_binance_api_timestamp(ts_to),
        log_format=log_format,
    )
    candles = []
    for result in results:
        timestamp = get_binance_candle_timestamp(result)
        if timestamp < timestamp_from:
            continue
        candle = {
            "timestamp": timestamp,
            "open": Decimal(str(result[1])),
            "high": Decimal(str(result[2])),
            "low": Decimal(str(result[3])),
            "close": Decimal(str(result[4])),
            "notional": Decimal(str(result[5])),
        }
        if symbol_type == SymbolType.PERPETUAL and len(result) > 8:
            candle["trades"] = parse_trade_count(result[8], venue="Binance Futures")
        candles.append(candle)
    if any(candle["timestamp"] > ts_to for candle in candles):
        raise ValueError("Binance candle response exceeds its requested window")
    venue = (
        Exchange.BINANCE_FUTURES
        if symbol_type == SymbolType.PERPETUAL
        else Exchange.BINANCE
    )
    return candles_to_data_frame(
        timestamp_from, timestamp_to, candles, source=(venue, api_symbol, interval)
    )


def binance_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    interval: str = "1m",
    resolution: str | int | None = None,
    symbol_type: str = SymbolType.SPOT,
    limit: int | None = None,
    log_format: str | None = None,
) -> DataFrame:
    interval = get_binance_interval(resolution if resolution is not None else interval)
    return fetch_binance_format_candles(
        api_symbol,
        timestamp_from,
        timestamp_to,
        interval=interval,
        symbol_type=symbol_type,
        limit=int(limit or CANDLE_MAX_RESULTS),
        log_format=log_format,
    )
