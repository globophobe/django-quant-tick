import logging
import os
import time
from datetime import datetime, timedelta

import httpx2

from quant_tick.controllers import HTTPX_ERRORS
from quant_tick.lib import get_current_time

from .constants import BINANCE_API_KEY, BINANCE_MAX_WEIGHT, MAX_WEIGHT

logger = logging.getLogger(__name__)

RATE_LIMIT_STATUS_CODES = {418, 429}


class BinanceTradeHistoryExhausted(RuntimeError):
    """USD-M aggregate trades are outside the venue's retained REST history."""


def format_binance_api_timestamp(timestamp: datetime) -> int:
    return int(timestamp.timestamp() * 1000)  # Millisecond


def get_binance_api_sleep_duration() -> float:
    now = get_current_time()
    current_minute = now.replace(second=0, microsecond=0)
    next_minute = current_minute + timedelta(minutes=1)
    delta = next_minute - now
    return delta.total_seconds()


def get_binance_api_response(
    get_api_url: str,
    base_url: str,
    timestamp_from: datetime | None = None,
    pagination_id: int | None = None,
    reverse: bool = True,
    retry: int = 30,
) -> list[dict]:
    try:
        api_key = os.environ.get(BINANCE_API_KEY)
        headers = {"X-MBX-APIKEY": api_key} if api_key else None
        url = get_api_url(
            base_url, timestamp_from=timestamp_from, pagination_id=pagination_id
        )
        response = httpx2.get(url, headers=headers)
        if response.status_code == 200:
            weight = response.headers.get("x-mbx-used-weight-1m", 0)
            max_weight = os.environ.get(BINANCE_MAX_WEIGHT, MAX_WEIGHT)
            if int(weight) >= int(max_weight):
                sleep_duration = get_binance_api_sleep_duration()
                logger.info(f"Max requests, sleeping {sleep_duration} seconds")
                time.sleep(sleep_duration)
            data = response.json()
            if not isinstance(data, list):
                raise ValueError("Binance history response must be a list")
            if reverse:
                data.reverse()  # Descending order, please
            return data
        else:
            response.raise_for_status()
    except HTTPX_ERRORS as error:
        if (
            isinstance(error, httpx2.HTTPStatusError)
            and error.response.status_code == 400
            and error.request.url.path == "/fapi/v1/aggTrades"
        ):
            try:
                payload = error.response.json()
            except ValueError:
                payload = None
            if isinstance(payload, dict) and payload.get("code") == -4166:
                raise BinanceTradeHistoryExhausted(
                    "Binance aggregate trade history is exhausted"
                ) from error
        if retry > 0:
            sleep_duration = 1.0
            if (
                isinstance(error, httpx2.HTTPStatusError)
                and error.response.status_code in RATE_LIMIT_STATUS_CODES
            ):
                retry_after = error.response.headers.get("Retry-After", 1)
                sleep_duration = max(0.0, float(retry_after))
                logger.info(
                    "HTTP %s, sleeping %s seconds",
                    error.response.status_code,
                    sleep_duration,
                )
            time.sleep(sleep_duration)
            retry -= 1
            return get_binance_api_response(
                get_api_url,
                base_url,
                timestamp_from=timestamp_from,
                pagination_id=pagination_id,
                reverse=reverse,
                retry=retry,
            )
        raise
