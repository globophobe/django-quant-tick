"""Compare daily quantities and trade counts without rebuilding trade files.

TradeData summaries are compared with fresh venue candles using collection's
quantity tolerance. Missing saved counts cannot certify reported venue counts.
Stored CandleData and opening/closing cache remainders are
then reconciled with those summaries. Cache boundaries must match the requested
interval; pending candle timestamps delimit the completed candle rows.
"""

from collections import Counter
from datetime import timedelta
from decimal import Decimal, InvalidOperation

import pandas as pd
from django.db.models import Count, Sum

from quant_tick.constants import Exchange
from quant_tick.exchanges.api import candles_api
from quant_tick.exchanges.hyperliquid.candles import native_hyperliquid_candles
from quant_tick.lib import resample_candles
from quant_tick.lib.candles import observed_quantity_field
from quant_tick.lib.dataframe import is_decimal_close
from quant_tick.models import CandleCache, CandleData, TradeData

QUANTITIES = ("volume", "notional")


class AuditUnavailable(ValueError):
    pass


def quantities(data):
    try:
        values = {key: Decimal(str(data[key])) for key in QUANTITIES}
    except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
        raise AuditUnavailable(
            "Missing or invalid volume/notional in saved state"
        ) from exc
    if any(not value.is_finite() for value in values.values()):
        raise AuditUnavailable("Invalid volume/notional in saved state")
    return values


def trade_totals(symbol, start, end):
    totals = dict.fromkeys(QUANTITIES, Decimal(0))
    ticks = Decimal(0)
    flags = Counter()
    cursor = start
    rows = TradeData.objects.overlapping(symbol, start, end, (1, 60, 1440)).only(
        "timestamp", "frequency", "json_data", "ok"
    )
    for row in rows:
        upper = row.timestamp + timedelta(minutes=row.frequency)
        if row.timestamp != cursor or upper > end:
            raise AuditUnavailable(
                f"Trade partition gap, overlap or partial boundary at {cursor}"
            )
        if row.json_data is None and row.ok is True:
            values = dict.fromkeys(QUANTITIES, Decimal(0))
            count = 0
        else:
            candle = (row.json_data or {}).get("candle")
            values = quantities(candle)
            count = candle.get("ticks")
        if count is None:
            ticks = None
        elif ticks is not None:
            try:
                ticks += Decimal(str(count))
            except (InvalidOperation, ValueError) as exc:
                raise AuditUnavailable("Invalid saved trade count") from exc
        for key in QUANTITIES:
            totals[key] += values[key]
        flags[str(row.ok)] += 1
        cursor = upper
    if cursor != end:
        raise AuditUnavailable(f"Trade partition gap at {cursor} to {end}")
    if ticks is not None:
        if not ticks.is_finite():
            raise AuditUnavailable("Invalid saved trade count")
        totals["ticks"] = ticks
    return totals, dict(flags)


def daily_candles(symbol, start, end):
    if symbol.exchange == Exchange.HYPERLIQUID:
        return native_hyperliquid_candles(symbol.api_symbol, start, end, "1d")
    if symbol.exchange == Exchange.DERIBIT:
        # Native daily candles start at 08:00 UTC; the audit uses midnight.
        hourly = candles_api(symbol, start, end, resolution="1h")
        if not hourly.empty and (
            hourly.index.has_duplicates
            or not hourly.index.equals(hourly.index.floor("h"))
        ):
            raise AuditUnavailable("Duplicate or misaligned Deribit hourly candles")
        return resample_candles(
            hourly,
            timestamp_from=start,
            timestamp_to=end,
            resolution_minutes=1440,
            source_resolution_minutes=60,
        )
    return candles_api(symbol, start, end, resolution="1d")


def check_exchange(symbol, start, totals, reference):
    reference = reference.loc[reference.index == start]
    if len(reference) > 1:
        raise AuditUnavailable(f"Duplicate exchange candles at {start}")
    if (
        "trades" in reference
        and reference.trades.notna().any()
        and "ticks" not in totals
    ):
        raise AuditUnavailable("Missing saved trade counts for exchange comparison")
    saved = pd.DataFrame([totals], index=[start])
    if not any(totals.values()):
        saved = saved.iloc[:0]
    verdict = TradeData.compare_candles(symbol, saved, reference)
    ok = verdict.ok
    candle = reference.iloc[0] if len(reference) else None
    key = observed_quantity_field(verdict.primary_quantity, candle)
    expected = candle[key] if candle is not None else None
    if pd.isna(expected):
        expected = None
    actual = totals[key]
    if (
        key == "notional"
        and actual == expected == 0
        and _quote_volume_mismatch(totals["volume"], candle, empty_day=saved.empty)
    ):
        key = "volume"
        actual, expected = totals[key], candle[key]
        ok = False
    counts = None
    if candle is not None and pd.notna(candle.get("trades")):
        actual_count = totals["ticks"]
        expected_count = Decimal(str(candle["trades"]))
        counts = {
            "trade_data": actual_count,
            "exchange_quantity": expected_count,
            "difference": actual_count - expected_count
            if actual_count is not None
            else None,
        }
        if (
            ok is False
            and verdict.ticks_mismatch
            and counts["difference"] not in (None, 0)
            and expected is not None
            and is_decimal_close(actual, expected)
        ):
            key, actual, expected = "ticks", actual_count, expected_count
    return {
        "status": "PASS" if ok is True else "FAIL" if ok is False else "UNKNOWN",
        "quantity": key,
        "trade_data": actual,
        "exchange_quantity": expected,
        "difference": actual - expected if expected is not None else None,
        **({"trade_counts": counts} if counts is not None else {}),
    }


def _quote_volume_mismatch(saved_volume, candle, *, empty_day):
    """The daily audit checks quote turnover when both base quantities are zero."""
    reported = candle.get("volume")
    if pd.isna(reported):
        return False
    if empty_day:
        # Even a tiny nonzero turnover contradicts an empty day.
        return saved_volume != reported
    return not is_decimal_close(saved_volume, reported)


def cache_at(candle, boundary, *, allow_initial=False):
    row = candle.get_candle_cache(boundary, boundary, retry=True)
    if row and row.timestamp + timedelta(minutes=row.frequency) == boundary:
        return row.json_data
    if allow_initial and row is None:
        first = CandleCache.objects.filter(candle=candle).first()
        if (
            first
            and first.timestamp == boundary
            and not CandleData.objects.filter(
                candle=candle, timestamp__lt=boundary
            ).exists()
        ):
            return candle.get_initial_cache(boundary)
    raise AuditUnavailable(f"No cache ending at {boundary}")


def pending_totals(state):
    if not isinstance(state, dict):
        raise AuditUnavailable("Invalid candle cache")
    if "next" not in state:
        return dict.fromkeys(QUANTITIES, Decimal(0))
    return quantities(state["next"])


def check_candle(candle, start, end, totals):
    opening = cache_at(candle, start, allow_initial=True)
    closing = cache_at(candle, end)
    before = pending_totals(opening)
    after = pending_totals(closing)
    lower = candle.get_retry_timestamp_delete_from(start, opening)
    upper = candle.get_retry_timestamp_delete_from(end, closing)
    if lower > upper:
        raise AuditUnavailable("Pending candle boundaries run backwards")
    pending_boundaries = set()
    if "next" in opening:
        pending_boundaries.add(lower)
    if "next" in closing:
        pending_boundaries.add(upper)
    for boundary in pending_boundaries:
        if CandleData.objects.filter(candle=candle, timestamp=boundary).count() > 1:
            raise AuditUnavailable(
                f"Multiple candles share the boundary timestamp {boundary}"
            )
    completed = CandleData.objects.filter(
        candle=candle, timestamp__gte=lower, timestamp__lt=upper
    ).aggregate(count=Count("pk"), **{key: Sum(key) for key in QUANTITIES})
    comparisons = {}
    for key in QUANTITIES:
        amount = completed[key] or Decimal(0)
        accounted = amount + after[key] - before[key]
        comparisons[key] = {
            "trade_data": totals[key],
            "completed": amount,
            "pending_start": before[key],
            "pending_end": after[key],
            "accounted": accounted,
            "difference": accounted - totals[key],
        }
    return {
        "status": "PASS"
        if all(
            is_decimal_close(value["accounted"], value["trade_data"])
            for value in comparisons.values()
        )
        else "FAIL",
        "completed_candles": completed["count"],
        "candle_from": lower,
        "candle_to": upper,
        "quantities": comparisons,
    }
