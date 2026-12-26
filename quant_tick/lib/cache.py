from datetime import datetime
from decimal import Decimal

from pandas import DataFrame

from .candles import aggregate_candle
from .volume_brackets import merge_volume_brackets


def get_next_cache(
    data_frame: DataFrame,
    cache_data: dict,
    timestamp: datetime | None = None,
    min_volume_exponent: int | None = None,
    min_notional_exponent: int | None = None,
    volume_brackets: list | None = None,
) -> dict:
    """Update cache_data["next"] with this slice of the unfinished candle."""
    values = aggregate_candle(
        data_frame,
        timestamp,
        min_volume_exponent=min_volume_exponent,
        min_notional_exponent=min_notional_exponent,
        volume_brackets=volume_brackets,
    )
    if values is None:
        return cache_data
    if "next" in cache_data:
        previous_values = cache_data.pop("next")
        cache_data["next"] = merge_cache(previous_values, values)
    else:
        cache_data["next"] = values
    return cache_data


def merge_cache(previous: dict, current: dict) -> dict:
    """Merge earlier trades into current in place and return it.

    Keep the earlier opening time and price and the later close.
    """
    if "volumeBrackets" in previous or "volumeBrackets" in current:
        current["volumeBrackets"] = merge_volume_brackets(
            previous.get("volumeBrackets"), current.get("volumeBrackets")
        )
    current["timestamp"] = previous["timestamp"]
    current["open"] = previous["open"]
    current["high"] = max(current["high"], previous["high"])
    current["low"] = min(current["low"], previous["low"])

    for key in (
        "volume",
        "buyVolume",
        "notional",
        "buyNotional",
        "ticks",
        "buyTicks",
        "roundVolume",
        "roundBuyVolume",
        "roundVolumeSumNotional",
        "roundBuyVolumeSumNotional",
        "roundNotional",
        "roundBuyNotional",
        "roundNotionalSumVolume",
        "roundBuyNotionalSumVolume",
    ):
        if key in previous or key in current:
            current[key] = current.get(key, Decimal(0)) + previous.get(key, Decimal(0))

    return current
