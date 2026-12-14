from datetime import UTC, datetime, timedelta
from functools import partial

from quant_tick.controllers import iter_api

from .api import get_binance_api_response
from .constants import MIN_ELAPSED_PER_REQUEST, SPOT_API_URL, TRADE_MAX_RESULTS

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def get_binance_trades_url(
    url: str,
    timestamp_from: datetime | None = None,
    pagination_id: int | None = None,
) -> str:
    if pagination_id:
        return url + f"&fromId={pagination_id}"
    return url


def get_binance_trades_pagination_id(
    timestamp: datetime,
    last_data: list | None = None,
    data: list | None = None,
) -> int | None:
    if not data:
        return None
    oldest_id = int(data[-1]["id"])
    if oldest_id == 1:
        return None
    return max(1, oldest_id - len(data))


def get_binance_trades_timestamp(trade: dict) -> datetime:
    return EPOCH + timedelta(milliseconds=int(trade["time"]))


def get_trades(
    symbol: str,
    timestamp_from: datetime,
    pagination_id: int,
    log_format: str | None = None,
) -> list[dict]:
    url = f"{SPOT_API_URL}/historicalTrades?symbol={symbol}&limit={TRADE_MAX_RESULTS}"
    return iter_api(
        url,
        get_binance_trades_pagination_id,
        get_binance_trades_timestamp,
        partial(get_binance_api_response, get_binance_trades_url),
        TRADE_MAX_RESULTS,
        MIN_ELAPSED_PER_REQUEST,
        timestamp_from=timestamp_from,
        pagination_id=pagination_id,
        log_format=log_format,
    )
