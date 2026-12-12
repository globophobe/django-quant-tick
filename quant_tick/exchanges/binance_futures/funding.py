from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation

import pandas as pd
from pandas import DataFrame

from quant_tick.exchanges.binance.api import get_binance_api_response
from quant_tick.exchanges.funding import ExchangeFunding, funding_integer

from .constants import API_URL

BINANCE_FUNDING_MAX_RESULTS = 1000
BINANCE_DEFAULT_FUNDING_INTERVAL = timedelta(hours=8)


class BinanceFuturesFunding(ExchangeFunding):
    interval = pd.Timedelta("8h")
    timestamp_anomaly_tolerance = pd.Timedelta("1min")


def parse_optional_decimal(value: object) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def format_binance_funding_timestamp(timestamp: datetime) -> int:
    return int(timestamp.timestamp() * 1000)


def get_binance_funding_url(
    url: str,
    timestamp_from: datetime | None = None,
    pagination_id: int | None = None,
) -> str:
    return url


def get_binance_funding_response(base_url: str) -> list[dict]:
    return get_binance_api_response(
        get_binance_funding_url,
        base_url,
        reverse=False,
    )


def get_binance_futures_funding_interval(api_symbol: str) -> timedelta:
    """Get Binance Futures funding interval."""
    symbol = str(api_symbol).strip().upper()
    rows = get_binance_funding_response(f"{API_URL}/fundingInfo")
    if not isinstance(rows, list):
        raise TypeError("Binance funding metadata must be a list")
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("symbol"), str)
        or not item["symbol"].strip()
        for item in rows
    ):
        raise ValueError("Binance funding override lacks its market symbol")
    matching = [item for item in rows if item.get("symbol") == symbol]
    if not matching:
        return BINANCE_DEFAULT_FUNDING_INTERVAL
    if len(matching) != 1:
        raise ValueError(f"Binance funding interval is ambiguous for {symbol}.")

    try:
        hours = funding_integer(
            matching[0]["fundingIntervalHours"], field="Funding interval"
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Binance funding interval is invalid for {symbol}.") from exc
    if hours <= 0:
        raise ValueError(f"Binance funding interval is invalid for {symbol}.")
    return timedelta(hours=hours)


def binance_futures_funding(
    api_symbol: str,
    timestamp_from: datetime,
    timestamp_to: datetime,
    *,
    funding_interval: str | timedelta | pd.Timedelta | None = None,
) -> DataFrame:
    """Fetch Binance Futures funding."""
    columns = ["funding_rate", "mark_price"]
    if timestamp_to <= timestamp_from:
        return BinanceFuturesFunding.empty_frame(columns)

    cursor, fetch_to = BinanceFuturesFunding.fetch_window(
        timestamp_from, timestamp_to, interval=funding_interval
    )
    rows = []
    while cursor < fetch_to:
        url = (
            f"{API_URL}/fundingRate"
            f"?symbol={str(api_symbol).strip()}"
            f"&startTime={format_binance_funding_timestamp(cursor)}"
            f"&endTime={format_binance_funding_timestamp(fetch_to) - 1}"
            f"&limit={BINANCE_FUNDING_MAX_RESULTS}"
        )
        data = get_binance_funding_response(url)
        if not isinstance(data, list):
            raise TypeError("Binance funding must be a list")
        for item in data:
            if (
                item.get("symbol", str(api_symbol).strip().upper())
                != str(api_symbol).strip().upper()
            ):
                raise ValueError("Binance funding returned an unexpected market")
        if not data:
            break
        rows.extend(data)
        last_time = max(funding_integer(item["fundingTime"]) for item in data)
        next_cursor = pd.to_datetime(last_time + 1, unit="ms", utc=True).to_pydatetime()
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(data) < BINANCE_FUNDING_MAX_RESULTS:
            break

    if not rows:
        return BinanceFuturesFunding.empty_frame(columns)

    df = DataFrame(
        {
            "timestamp": pd.to_datetime(
                [funding_integer(item["fundingTime"]) for item in rows],
                unit="ms",
                utc=True,
            ),
            "funding_rate": [Decimal(str(item["fundingRate"])) for item in rows],
            "mark_price": [
                parse_optional_decimal(item.get("markPrice")) for item in rows
            ],
        }
    )
    return BinanceFuturesFunding.normalize_frame(
        df,
        timestamp_from,
        timestamp_to,
        interval=funding_interval,
    ).sort_index(kind="stable")
