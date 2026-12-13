"""Recheck complete hours and days before the ordinary trade retry.

Only a complete, verified replacement can displace a selectively repaired
partition. Leave an inconclusive repair retryable without sending the same
window through the regular collector again during this run.

If a full day needs the ordinary collector, keep its original coverage until
the collector has supplied every window, including confirmed quiet periods.
"""

import logging
from contextlib import contextmanager
from datetime import timedelta
from itertools import batched

import pandas as pd

from quant_tick.constants import RETRY_INDETERMINATE, Exchange, FileData, Frequency
from quant_tick.lib import (
    get_current_time,
    has_timestamps,
    has_zero_trade_candle,
    iter_missing,
    iter_window,
    parse_datetime,
)
from quant_tick.lib.candles import validation_minutes
from quant_tick.lib.trade_partition import TradePartition
from quant_tick.models import Candle, TradeData
from quant_tick.models.task_state import close_old_task_connections
from quant_tick.services.trade_coverage import source_snapshot

logger = logging.getLogger(__name__)


def retry_windows(symbol, start, end, retry, *, get_source, assert_lease_owned):
    """Handle whole stored partitions and yield remaining collection ranges."""
    bounds = symbol.clamp_timestamp_range(start, end)
    if not bounds:
        return
    start, end = bounds
    closed = min(end, get_current_time())
    if closed - start < timedelta(hours=1):
        yield start, end, None
        return

    rows = TradeData.objects.filter(
        symbol=symbol,
        timestamp__gte=start,
        timestamp__lt=closed,
        frequency__in=(Frequency.HOUR, Frequency.DAY),
    ).order_by("-timestamp")
    rows = (
        rows.exclude(ok=True) if retry == RETRY_INDETERMINATE else rows.filter(ok=False)
    )
    for row in rows:
        upper = row.timestamp + timedelta(minutes=row.frequency)
        if upper > closed:
            continue
        replacement = None
        if not _retry(symbol, row, upper, get_source, assert_lease_owned):
            if row.frequency != Frequency.DAY:
                continue
            replacement = DailyReplacement(symbol, row, assert_lease_owned)
        if upper < end:
            yield upper, end, None
        if replacement is not None:
            yield row.timestamp, upper, replacement
            if not replacement.complete:
                logger.warning(
                    "Keeping %s trades at %s after an incomplete daily retry",
                    symbol,
                    row.timestamp,
                )
                replacement.pending.clear()
        end = row.timestamp
    if start < end:
        yield start, end, None


class DailyReplacement:
    """Keep the original day until every replacement window has arrived.

    Collectors can visit quiet hours first or last. Buffer only the encoded
    files for one day and commit as soon as coverage is complete, so archive
    follow-up sees the new rows.
    """

    def __init__(self, symbol, row, assert_lease_owned):
        self.symbol = symbol
        self.row = row
        self.assert_lease_owned = assert_lease_owned
        self.pending = {}
        self.complete = False

    def stage(self, part):
        self.pending[part.timestamp] = part
        if sum(p.frequency for p in self.pending.values()) != Frequency.DAY:
            return
        start = self.row.timestamp
        end = start + timedelta(days=1)
        cursor = start
        for at, row in sorted(self.pending.items()):
            if at != cursor:
                return
            cursor += timedelta(minutes=row.frequency)

        try:
            with _locked_original(self.symbol, self.row, end, self.assert_lease_owned):
                Candle.invalidate_from(self.symbol, start, end)
                TradeData.objects.cleanup(self.symbol, start, end, Frequency.DAY)
                for row in self.pending.values():
                    row.save(force_insert=True)
                if self.assert_lease_owned:
                    self.assert_lease_owned()
        except Exception:
            for row in self.pending.values():
                row.discard_uploads()
            raise
        self.pending.clear()
        self.complete = True


def _covers_partition(symbol, start, end, candles):
    # Native Hyperliquid candles can be sparse. The combined native and
    # QuickNode bounds determine how far back the reference reaches.
    lower = parse_datetime(candles.attrs.get("coverage_start", start))
    upper = parse_datetime(candles.attrs.get("coverage_end", end))
    if not (lower <= start and end <= upper):
        return False
    # Phoenix must account for quiet minutes because even a fill can have
    # zero base and quote quantities.
    return symbol.exchange != Exchange.PHOENIX or has_timestamps(
        start, end, candles.index
    )


def _retry(symbol, row, end, get_source, assert_lease_owned):
    start = row.timestamp
    fields = symbol.trade_data_fields
    present = {field for field in FileData if row.has_data_frame(field)}
    if not fields or (present != set(fields) and (present or row.json_data or row.uid)):
        # Summary-only history cannot establish which minutes were traded.
        return False
    candles, controller = get_source(symbol, start, end)
    if not _covers_partition(symbol, start, end, candles):
        logger.warning("Incomplete candle coverage for %s at %s", symbol, start)
        return True
    saved = {
        field: row.get_data_frame(field) if present else pd.DataFrame()
        for field in fields
    }
    totals = [validation_minutes(frame) for frame in saved.values()]
    failed = set()
    if symbol.exchange == Exchange.PHOENIX:
        # Recheck minutes lacking both saved fills and a reported count.
        unknown = candles.index
        if "trades" in candles:
            unknown = unknown[candles.trades.isna()]
        for frame in totals:
            failed.update(unknown.difference(frame.index))
    mismatches = [
        frame
        for frame in totals
        if TradeData.compare_candles(symbol, frame, candles).ok is not True
    ]
    if not mismatches and not failed:
        _commit(symbol, row, end, candles, assert_lease_owned)
        return True

    if controller is None:
        return False
    failed.update(_failed_minutes(symbol, mismatches, candles))
    if not failed:
        logger.warning(
            "Cannot verify %s trades at %s from the available candles", symbol, start
        )
        return True

    replacements = []
    for lower, upper in iter_missing(start, end, [], timestamps=failed):
        patches = controller.retry_partitions(lower, upper, candles)
        if patches is None:
            logger.warning(
                "No replacement trades available for %s at %s", symbol, lower
            )
            return True
        observed = set()
        for patch in patches:
            frame = patch.validation_frame
            if len(frame):
                observed.update(frame.timestamp.dt.floor("min"))
        for minute, stop in iter_window(lower, upper):
            if minute not in observed and not has_zero_trade_candle(
                symbol.exchange, candles, minute, stop
            ):
                logger.warning(
                    "Preserving %s trades after an empty retry at %s", symbol, minute
                )
                return True
        replacements.extend(patches)

    merged, uid = _merge(row, saved, replacements, failed)
    if any(
        TradeData.compare_candles(symbol, validation_minutes(frame), candles).ok
        is not True
        for frame in merged
        if frame is not None
    ):
        logger.warning(
            "Preserving %s trades at %s after an incomplete retry", symbol, start
        )
        return True
    _commit(symbol, row, end, candles, assert_lease_owned, merged, uid)
    return True


def _failed_minutes(symbol, mismatches, candles):
    """Skip matching batches before running the venue comparison minute by minute."""
    failed = set()
    for frame in mismatches:
        for batch in batched(frame.index.union(candles.index), Frequency.HOUR):
            actual = frame.loc[frame.index.isin(batch)]
            expected = candles.loc[candles.index.isin(batch)]
            if TradeData.compare_candles(symbol, actual, expected).ok is True:
                continue
            for minute in batch:
                saved = actual.loc[actual.index == minute]
                reference = expected.loc[expected.index == minute]
                if TradeData.compare_candles(symbol, saved, reference).ok is False:
                    failed.add(minute)
    return failed


def _merge(row, saved, replacements, failed):
    """Order by minute only. Each source owns the exact order inside its minute."""
    merged = []
    for index, field in enumerate(
        (FileData.RAW, FileData.AGGREGATED, FileData.FILTERED)
    ):
        if field not in saved:
            merged.append(None)
            continue
        frame = saved[field]
        parts = []
        if len(frame):
            keep = frame.loc[~frame.timestamp.dt.floor("min").isin(failed)]
            if len(keep):
                parts.append(keep)
        for patch in replacements:
            replacement = patch[index]
            if replacement is not None and len(replacement):
                parts.append(
                    replacement.drop(columns=["uid", "index"], errors="ignore")
                )
        if not parts:
            merged.append(pd.DataFrame())
        else:
            combined = pd.concat(parts, ignore_index=True)
            merged.append(
                combined.sort_values(
                    "timestamp",
                    key=lambda ts: ts.dt.floor("min"),
                    kind="stable",
                    ignore_index=True,
                )
            )

    # Parquet omits per-trade IDs. Keep the old cursor only if the first
    # observation survived, or use the first ID supplied by a replacement.
    partition = TradePartition(*merged)
    uid = ""
    if len(partition.validation_frame):
        first = partition.validation_frame.timestamp.iloc[0].floor("min")
        if first in failed:
            uid = next(
                p.uid
                for p in replacements
                if len(p.validation_frame)
                and p.validation_frame.timestamp.iloc[0].floor("min") == first
            )
        elif first == next(iter(saved.values())).timestamp.iloc[0].floor("min"):
            uid = row.uid
    return partition, uid


@contextmanager
def _locked_original(symbol, row, end, assert_lease_owned):
    close_old_task_connections()
    with TradeData.storage_transaction(symbol, assert_lease_owned):
        locked = TradeData.objects.select_for_update().overlapping(
            symbol,
            row.timestamp,
            end,
            (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
        )
        if source_snapshot(locked) != source_snapshot([row]):
            raise RuntimeError("TradeData changed during retry.")
        yield


def _commit(symbol, row, end, candles, assert_lease_owned, merged=None, uid=None):
    with _locked_original(symbol, row, end, assert_lease_owned):
        if merged is None:
            row.ok = True
            row.save(update_fields=["ok"])
        else:
            TradeData.write_partition(
                symbol,
                row.timestamp,
                end,
                row.frequency,
                candles,
                merged,
                source_uid=uid,
                compacted="roundVolume" in (row.json_data or {}).get("candle", {}),
            )
