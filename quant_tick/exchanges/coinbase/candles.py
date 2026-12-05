import logging
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial

from pandas import DataFrame

from quant_tick.lib import (
    candles_to_data_frame,
    iter_chunks,
    parse_fixed_resolution_minutes,
    resample_candles,
)

from .api import get_coinbase_api_response
from .constants import API_URL, CANDLE_MAX_RESULTS, MIN_ELAPSED_PER_REQUEST

logger = logging.getLogger(__name__)
COINBASE_GRANULARITY_BY_MINUTES = {
    1: 60,
    5: 300,
    15: 900,
    60: 3600,
    360: 21600,
    1440: 86400,
}


def get_coinbase_candle_url(
    url: str,
    timestamp_from: datetime,
    pagination_id: datetime | None,
    *,
    granularity: int,
    max_results: int,
) -> str:
    current_to = pagination_id or timestamp_from
    window = timedelta(seconds=granularity * max_results)
    window_from = max(timestamp_from, current_to - window)
    start = window_from.replace(tzinfo=None).isoformat()
    end = current_to - timedelta(microseconds=1)
    url += f"&start={start}&end={end.replace(tzinfo=None).isoformat()}"
    return url


def get_coinbase_candle_timestamp(candle: list) -> datetime:
    return datetime.fromtimestamp(candle[0], tz=UTC)


def get_coinbase_fetch_granularity(
    resolution: str | int | None,
) -> tuple[int, int]:
    """Get the largest Coinbase granularity that can be resampled."""
    target_minutes = parse_fixed_resolution_minutes(resolution)
    if target_minutes in COINBASE_GRANULARITY_BY_MINUTES:
        return target_minutes, COINBASE_GRANULARITY_BY_MINUTES[target_minutes]
    for minutes in sorted(COINBASE_GRANULARITY_BY_MINUTES, reverse=True):
        if target_minutes % minutes == 0:
            return target_minutes, COINBASE_GRANULARITY_BY_MINUTES[minutes]
    return target_minutes, COINBASE_GRANULARITY_BY_MINUTES[1]


def fetch_coinbase_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    *,
    granularity: int,
    log_format: str | None = None,
) -> DataFrame:
    """Visit every bounded page; quiet buckets do not establish history's end."""
    url = f"{API_URL}/products/{api_symbol}/candles?granularity={granularity}"
    results = []
    for start, end in iter_chunks(
        timestamp_from,
        timestamp_to,
        value=timedelta(seconds=granularity * CANDLE_MAX_RESULTS),
        reverse=True,
    ):
        request_start = time.monotonic()
        page = get_coinbase_api_response(
            partial(
                get_coinbase_candle_url,
                granularity=granularity,
                max_results=CANDLE_MAX_RESULTS,
            ),
            url,
            timestamp_from=start,
            pagination_id=end,
        )
        if not isinstance(page, list):
            raise TypeError("Coinbase candles must be a list")
        # Coinbase can include candles preceding the requested start.
        results.extend(
            candle
            for candle in page
            if start <= get_coinbase_candle_timestamp(candle) < end
        )
        if log_format:
            logger.info(log_format.format(timestamp=start.isoformat()))
        elapsed = time.monotonic() - request_start
        if elapsed < MIN_ELAPSED_PER_REQUEST:
            time.sleep(MIN_ELAPSED_PER_REQUEST - elapsed)
    candles = [
        {
            "timestamp": get_coinbase_candle_timestamp(candle),
            "open": Decimal(str(candle[3])),
            "high": Decimal(str(candle[2])),
            "low": Decimal(str(candle[1])),
            "close": Decimal(str(candle[4])),
            "notional": Decimal(str(candle[5])),
        }
        for candle in results
    ]
    filtered_candles = [
        candle for candle in candles if candle["timestamp"] >= timestamp_from
    ]
    return candles_to_data_frame(timestamp_from, timestamp_to, filtered_candles)


def coinbase_candles(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    granularity: int = 60,
    resolution: str | int | None = None,
    log_format: str | None = None,
) -> DataFrame:
    if resolution is None:
        target_minutes = granularity // 60
        fetch_granularity = granularity
    else:
        target_minutes, fetch_granularity = get_coinbase_fetch_granularity(resolution)
    data_frame = fetch_coinbase_candles(
        api_symbol,
        timestamp_from,
        timestamp_to,
        granularity=fetch_granularity,
        log_format=log_format,
    )
    if (fetch_granularity // 60) == target_minutes:
        return data_frame
    return resample_candles(
        data_frame,
        timestamp_from=timestamp_from,
        timestamp_to=timestamp_to,
        resolution_minutes=target_minutes,
        source_resolution_minutes=fetch_granularity // 60,
    )
