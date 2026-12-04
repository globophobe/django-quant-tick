from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from itertools import pairwise

from pandas import DataFrame, DatetimeIndex

from quant_tick.controllers import iter_api, throttle_api_requests
from quant_tick.lib import (
    candles_to_data_frame,
    get_interval_limit,
    get_interval_offset,
    parse_datetime,
    parse_fixed_resolution_minutes,
    resample_candles,
    validate_candle_timestamps,
)

from .api import format_bitfinex_api_timestamp, get_bitfinex_api_response
from .constants import (
    API_URL,
    BITFINEX_MAX_REQUESTS_RESET,
    BITFINEX_TOTAL_REQUESTS,
    CANDLE_MAX_RESULTS,
    MAX_REQUESTS,
    MAX_REQUESTS_RESET,
    MIN_ELAPSED_PER_REQUEST,
)

BITFINEX_TIME_FRAMES_BY_MINUTES = {
    1: "1m",
    5: "5m",
    15: "15m",
    30: "30m",
    60: "1h",
    180: "3h",
    360: "6h",
    720: "12h",
    1440: "1D",
    10080: "1W",
    20160: "14D",
}

BITFINEX_SUPPORTED_TIME_FRAMES = set(BITFINEX_TIME_FRAMES_BY_MINUTES.values()) | {"1M"}
# Weekly opens are Monday; 14D uses the Unix epoch's Thursday grid.
BITFINEX_CANDLE_OFFSETS = {10080: 4 * 1440}


def get_bitfinex_candle_url(url: str, pagination_id: int) -> str:
    """Get Bitfinex candle URL."""
    if pagination_id:
        url += f"&end={pagination_id}"
    return url


def get_bitfinex_candle_pagination_id(
    timestamp: datetime, last_data: list | None = None, data: list | None = None
) -> int | None:
    """Get Bitfinex candle pagination ID."""
    data = data or []
    if len(data):
        # Re-read and verify the inclusive boundary before removing its repeat.
        return data[-1][0]


def get_bitfinex_candle_timestamp(candle: dict) -> datetime:
    """Get Bitfinex candle timestamp."""
    return parse_datetime(candle[0], unit="ms")


def get_bitfinex_fetch_time_frame(
    resolution: str | int | None,
) -> tuple[int | None, str]:
    """Get the largest Bitfinex time frame that can be resampled."""
    if resolution is None:
        return 1, "1m"
    if isinstance(resolution, str):
        raw = resolution.strip()
        if raw in BITFINEX_SUPPORTED_TIME_FRAMES:
            if raw == "1M":
                return None, raw
            return parse_fixed_resolution_minutes(raw), raw
    target_minutes = parse_fixed_resolution_minutes(resolution)
    if target_minutes in BITFINEX_TIME_FRAMES_BY_MINUTES:
        return target_minutes, BITFINEX_TIME_FRAMES_BY_MINUTES[target_minutes]
    # Resampled targets use the epoch grid, which native weekly bars do not share.
    for minutes in sorted(BITFINEX_TIME_FRAMES_BY_MINUTES, reverse=True):
        if minutes not in BITFINEX_CANDLE_OFFSETS and target_minutes % minutes == 0:
            return target_minutes, BITFINEX_TIME_FRAMES_BY_MINUTES[minutes]
    return target_minutes, "1m"


def _validate_bitfinex_candle_timestamps(index, time_frame):
    minutes = None if time_frame == "1M" else parse_fixed_resolution_minutes(time_frame)
    validate_candle_timestamps(
        index,
        minutes or 1440,
        offset_minutes=BITFINEX_CANDLE_OFFSETS.get(minutes, 0),
    )
    if minutes is None and not (index.day == 1).all():
        raise ValueError("Source candle timestamps are not aligned to calendar months.")


def _candle_decimal(value):
    try:
        if isinstance(value, bool):
            raise TypeError
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError
        return number
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("Invalid Bitfinex candle number.") from exc


def _decode_candle(row):
    opened, closed, high, low, notional = map(_candle_decimal, row[1:])
    if (
        not 0 < low <= min(opened, closed) <= max(opened, closed) <= high
        or notional < 0
    ):
        raise ValueError("Invalid Bitfinex candle prices or quantity.")
    return {
        "timestamp": get_bitfinex_candle_timestamp(row),
        "open": opened,
        "high": high,
        "low": low,
        "close": closed,
        "notional": notional,
    }


def fetch_bitfinex_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    *,
    time_frame: str,
    log_format: str | None = None,
) -> DataFrame:
    """Validate the requested history and its adjacent native interval.

    Inclusive pages repeat one verified boundary. Once that boundary reaches the
    requested start, only two rows are needed to check it for conflicting duplicates.
    The preceding interval catches an opening timestamp shifted just outside the
    request without validating unrelated older history.
    """
    # Fetch the whole half-open window so malformed final opens are validated too.
    ts_to = timestamp_to - timedelta(milliseconds=1)
    # Two rows allow an inclusive page to advance beyond its shared boundary.
    max_results = max(
        2,
        get_interval_limit(timestamp_from, ts_to, time_frame, CANDLE_MAX_RESULTS),
    )
    throttle_api_requests(
        BITFINEX_MAX_REQUESTS_RESET,
        BITFINEX_TOTAL_REQUESTS,
        MAX_REQUESTS_RESET,
        MAX_REQUESTS,
    )
    base_url = f"{API_URL}/candles/trade:{time_frame}:{api_symbol}/hist"
    url = f"{base_url}?limit={max_results}"
    first_open = format_bitfinex_api_timestamp(timestamp_from)
    validation_from = timestamp_from - get_interval_offset(time_frame)
    validation_id = format_bitfinex_api_timestamp(validation_from)
    boundary = None

    def fetch_page(url, *, timestamp_from, pagination_id):
        nonlocal boundary
        if boundary is not None and boundary[0] <= first_open:
            url = f"{base_url}?limit=2"
        page = get_bitfinex_api_response(
            get_bitfinex_candle_url,
            url,
            timestamp_from=timestamp_from,
            pagination_id=pagination_id,
        )
        if not isinstance(page, list) or any(
            not isinstance(row, list) or not row for row in page
        ):
            raise ValueError(
                "Invalid Bitfinex candle page: expected a list of candles."
            )
        for row in page:
            observed = _candle_decimal(row[0])
            if observed != observed.to_integral_value():
                raise ValueError("Invalid Bitfinex candle timestamp.")
            row[0] = int(observed)
        # Every timestamp controls pagination, including rows outside the request.
        if any(earlier[0] <= later[0] for earlier, later in pairwise(page)):
            raise ValueError("Duplicate or unordered Bitfinex candle timestamps.")
        if boundary is not None and (not page or page[0] != boundary):
            raise ValueError("Missing or conflicting Bitfinex candle page boundary.")
        if page and page[0][0] > pagination_id:
            raise ValueError("Bitfinex candle page exceeds the requested end.")
        relevant = [row for row in page if row[0] >= validation_id]
        # An initial page containing only old data still needs a valid candle
        # before it can establish an empty requested window.
        if not relevant and boundary is None and page:
            relevant = page[:1]
        if any(len(row) != 6 for row in relevant):
            raise ValueError("Invalid Bitfinex candle page: expected six fields.")
        if relevant and relevant[0][0] < validation_id:
            _decode_candle(relevant[0])
        boundary = page[-1] if page else None
        return page

    results, _, _ = iter_api(
        url,
        get_bitfinex_candle_pagination_id,
        get_bitfinex_candle_timestamp,
        fetch_page,
        max_results,
        MIN_ELAPSED_PER_REQUEST,
        # A full page ending exactly at the first open still needs a boundary check.
        timestamp_from=timestamp_from - timedelta(milliseconds=1),
        pagination_id=format_bitfinex_api_timestamp(ts_to),
        log_format=log_format,
    )
    candles = [
        _decode_candle(result)
        for index, result in enumerate(results)
        # Only the verified, identical overlap between adjacent pages is repeated.
        if (index == 0 or result[0] != results[index - 1][0])
        and get_bitfinex_candle_timestamp(result) >= validation_from
    ]
    if candles:
        _validate_bitfinex_candle_timestamps(
            DatetimeIndex([candle["timestamp"] for candle in reversed(candles)]),
            time_frame,
        )
    return candles_to_data_frame(timestamp_from, timestamp_to, candles)


def bitfinex_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    time_frame: str = "1m",
    resolution: str | int | None = None,
    log_format: str | None = None,
) -> DataFrame:
    """Validate native candles and resample with omitted zero-trade source bars."""
    requested = resolution if resolution is not None else time_frame
    target_minutes, fetch_time_frame = get_bitfinex_fetch_time_frame(requested)
    data_frame = fetch_bitfinex_candles(
        api_symbol,
        timestamp_from,
        timestamp_to,
        time_frame=fetch_time_frame,
        log_format=log_format,
    )
    if data_frame.empty:
        return data_frame
    source_minutes = (
        None
        if fetch_time_frame == "1M"
        else parse_fixed_resolution_minutes(fetch_time_frame)
    )
    _validate_bitfinex_candle_timestamps(data_frame.index, fetch_time_frame)
    if target_minutes is None or source_minutes == target_minutes:
        return data_frame.loc[
            data_frame.index + get_interval_offset(fetch_time_frame) <= timestamp_to
        ]
    return resample_candles(
        data_frame,
        timestamp_from=timestamp_from,
        timestamp_to=timestamp_to,
        resolution_minutes=target_minutes,
        source_resolution_minutes=source_minutes,
        missing_candles_are_zero=True,
    )
