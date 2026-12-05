import math
from datetime import datetime
from decimal import Decimal

from pandas import DataFrame

from .candles import aggregate_candle, set_variance_prices, variance_prices
from .volume_brackets import merge_volume_brackets


def get_next_cache(
    data_frame: DataFrame,
    cache_data: dict,
    timestamp: datetime | None = None,
    min_volume_exponent: int | None = None,
    min_notional_exponent: int | None = None,
    volume_brackets: list | None = None,
) -> dict:
    """Get next cache."""
    values = aggregate_candle(
        data_frame,
        timestamp,
        min_volume_exponent=min_volume_exponent,
        min_notional_exponent=min_notional_exponent,
        volume_brackets=volume_brackets,
    )
    if "next" in cache_data:
        previous_values = cache_data.pop("next")
        cache_data["next"] = merge_cache(previous_values, values)
    else:
        cache_data["next"] = values
    return cache_data


def merge_cache(previous: dict, current: dict) -> dict:
    """Compose summaries using the same positive-price path as direct aggregation."""
    previous_first, previous_last = variance_prices(previous)
    current_first, current_last = variance_prices(current)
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

    cross_var = _calc_cross_segment_variance(previous_last, current_first)
    current["realizedVariance"] += previous["realizedVariance"] + cross_var
    set_variance_prices(
        current, previous_first or current_first, current_last or previous_last
    )

    return current


def _calc_cross_segment_variance(
    prev_close: Decimal | None, curr_open: Decimal | None
) -> Decimal:
    """Calculate cross-segment variance from log return squared."""
    if prev_close is None or curr_open is None:
        return Decimal(0)
    prev_close_float = float(prev_close)
    curr_open_float = float(curr_open)
    if prev_close_float > 0 and curr_open_float > 0:
        log_ret = math.log(curr_open_float) - math.log(prev_close_float)
        return Decimal(str(log_ret**2))
    return Decimal(0)
