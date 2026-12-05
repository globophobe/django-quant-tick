import time
from datetime import UTC, datetime

import httpx2

from quant_tick.controllers import HTTPX_ERRORS

from .constants import API_URL, MIN_ELAPSED_PER_REQUEST


def to_millis(timestamp: datetime) -> int:
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=UTC)
    return int(timestamp.timestamp() * 1000)


def get_deribit_instrument_creation_timestamp(api_symbol: str) -> datetime:
    result = get_deribit_result(
        "get_instrument",
        {"instrument_name": str(api_symbol).strip()},
    )
    return datetime.fromtimestamp(
        int(result["creation_timestamp"]) / 1000,
        tz=UTC,
    )


def get_deribit_result(
    method: str,
    params: dict,
    retry: int = 30,
    *,
    api_url: str = API_URL,
):
    """Get Deribit API result."""
    attempts = retry + 1
    for attempt in range(attempts):
        start = time.time()
        try:
            response = httpx2.get(
                f"{api_url}/{method}",
                params=params,
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise TypeError("Deribit response must be an object")
            if payload.get("error"):
                raise RuntimeError(f"Deribit {method} error: {payload['error']}")
            return payload["result"]
        except HTTPX_ERRORS:
            if attempt == retry:
                raise
            time.sleep(1)
        finally:
            elapsed = time.time() - start
            if elapsed < MIN_ELAPSED_PER_REQUEST:
                time.sleep(MIN_ELAPSED_PER_REQUEST - elapsed)
    raise AssertionError("unreachable")
