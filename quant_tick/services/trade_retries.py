"""Recheck eligible hours and days that overlap the trade retry window.

Only a complete, verified replacement can displace a selectively repaired
partition. Leave an inconclusive repair retryable without sending the same
window through the regular collector again during this run.

If a full day needs the ordinary collector, keep its original coverage until
the collector has supplied every window, including confirmed quiet periods.
For Binance, also stage individual hours and minutes across both passes.
"""

import logging
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import batched, groupby

import pandas as pd

from quant_tick.constants import RETRY_INDETERMINATE, Exchange, FileData, Frequency
from quant_tick.controllers.rest import ExchangeREST
from quant_tick.controllers.s3 import ArchiveRetry, get_archive_followup_start
from quant_tick.lib import (
    filter_by_timestamp,
    get_current_time,
    get_min_time,
    has_zero_trade_candle,
    iter_timeframe,
)
from quant_tick.lib.candles import conflicting_tick_minutes, validation_minutes
from quant_tick.lib.trade_partition import TradePartition
from quant_tick.models import Candle, TradeData
from quant_tick.models.task_state import close_old_task_connections
from quant_tick.services.trade_coverage import TradeWritePlan

logger = logging.getLogger(__name__)


class PartialTradeRetry(ValueError):
    """A bounded manual retry would need to read beyond its requested range."""


@contextmanager
def report_empty_retries(symbol):
    """Report only minutes still missing fills after the collection passes."""
    missing = set()
    try:
        yield missing
    finally:
        if missing:
            with suppress(Exception):
                logger.error(
                    "Trade retry returned no fills for previously populated minutes on %s %s",
                    symbol.exchange,
                    symbol.api_symbol,
                    extra={
                        "symbol_id": symbol.pk,
                        "affected_minutes": len(missing),
                        "example_minute": min(missing).isoformat(),
                    },
                )


def retry_windows(
    writes: TradeWritePlan,
    start,
    end,
    retry,
    *,
    get_source,
    archive,
    assert_lease_owned,
    empty_retries,
    require_full_partitions=False,
):
    """Select by overlap, repair whole partitions and collect gaps within the request."""
    symbol = writes.symbol
    bounds = symbol.clamp_timestamp_range(start, end)
    if not bounds:
        return
    start, end = bounds
    now = get_current_time()
    closed = min(end, now)
    if start >= closed:
        return
    rows = TradeData.objects.overlapping(
        symbol, start, closed, (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY)
    ).order_by("-timestamp")
    rows = (
        rows.exclude(ok=True) if retry == RETRY_INDETERMINATE else rows.filter(ok=False)
    )
    partitions = []
    for row in rows:
        if row.frequency == Frequency.MINUTE:
            writes.include(row)
            continue
        stop = row.timestamp + timedelta(minutes=row.frequency)
        if row.timestamp < start or stop > closed:
            if require_full_partitions:
                raise PartialTradeRetry(
                    f"{symbol} retry must include the entire stored partition "
                    f"from {row.timestamp:%Y-%m-%d %H:%M} to {stop:%Y-%m-%d %H:%M} UTC."
                )
            if stop > now or not _can_repair(symbol, row):
                # A partial refetch cannot reconstruct the rest of this file.
                if row.timestamp < start:
                    start = stop
                else:
                    end = row.timestamp
                if start >= end:
                    return
                continue
            # Count the whole stored interval on both sides of the archive
            # coverage calculation. Only already-covered time is added.
            start = min(start, row.timestamp)
            end = max(end, stop)
        writes.include(row)
        partitions.append(row)
    for _, group in groupby(partitions, key=lambda row: row.timestamp.date()):
        day_rows = list(group)
        if archive is not None:
            selected = [row for row in day_rows if _can_repair(symbol, row)]
            if selected:
                day = get_min_time(selected[0].timestamp, "1d")
                lower = max(day, start)
                upper = min(day + timedelta(days=1), end)
                if upper < end:
                    yield from _collection_windows(
                        writes, upper, end, assert_lease_owned
                    )
                yield from _retry_archive_day(
                    writes,
                    lower,
                    upper,
                    retry,
                    selected,
                    get_source,
                    archive,
                    assert_lease_owned,
                    empty_retries,
                )
                end = lower
                continue
        for row in day_rows:
            selective = _can_repair(symbol, row)
            if not selective and row.frequency != Frequency.DAY:
                continue
            upper = row.timestamp + timedelta(minutes=row.frequency)
            # Commit newer gaps before a historical venue request can fail.
            if upper < end:
                yield from _collection_windows(writes, upper, end, assert_lease_owned)
            if selective:
                candles, controller = get_source(symbol, row.timestamp, upper)
                plan = _plan(
                    symbol, row, upper, candles, controller, assert_lease_owned
                )
                if plan is not None:
                    _repair(symbol, plan, assert_lease_owned, empty_retries)
            else:
                replacement = DailyReplacement(writes, row, assert_lease_owned)
                yield row.timestamp, upper, replacement, None
            end = row.timestamp
    yield from _collection_windows(writes, start, end, assert_lease_owned)


def _retry_archive_day(
    writes,
    start,
    end,
    retry,
    rows,
    get_source,
    archive,
    assert_lease_owned,
    empty_retries,
):
    """Plan every requested hour before reading the day's archive once."""
    symbol = writes.symbol
    hours = frozenset(row.timestamp for row in rows)
    gaps = []
    covered = timedelta(minutes=sum(row.frequency for row in rows))
    if covered < end - start:
        gaps = ArchiveRetry.gap_windows(symbol, start, end, retry, hours)

    # Both the stored rows and the iterator run newest first. Trim verified
    # edges before asking the venue for a potentially paginated reference.
    lower = rows[-1].timestamp
    upper = rows[0].timestamp + timedelta(minutes=rows[0].frequency)
    if gaps:
        lower = min(lower, gaps[-1][0])
        upper = max(upper, gaps[0][1])
    candles, controller = get_source(symbol, lower, upper)
    pending = []
    for row in rows:
        stop = row.timestamp + timedelta(minutes=row.frequency)
        reference = filter_by_timestamp(candles, row.timestamp, stop)
        plan = _plan(symbol, row, stop, reference, controller, assert_lease_owned)
        if plan is not None:
            pending.append(plan)

    minutes = set().union(*(plan.failed for plan in pending))
    repairs = ArchiveRetry(hours, gaps, candles, minutes)
    if gaps:
        yield from _collection_windows(
            writes, gaps[-1][0], gaps[0][1], assert_lease_owned, repairs
        )
    elif pending:
        archive(symbol, lower, upper, None, retry=True).collect_repairs(repairs)
    for plan in pending:
        _repair(symbol, plan, assert_lease_owned, empty_retries, repairs.frames)


def _collection_windows(writes, start, end, assert_lease_owned, repairs=None):
    # Only recent Binance archives have a second trade source. Bound the
    # staged files to one UTC day, including hours collected into gaps.
    if writes.symbol.exchange in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
        recent = get_archive_followup_start(start)
        if recent < end:
            for lower, upper in iter_timeframe(recent, end, reverse=True):
                yield (
                    lower,
                    upper,
                    DailyReplacement(writes, None, assert_lease_owned),
                    repairs,
                )
            end = recent
    if start < end:
        yield start, end, None, repairs


class DailyReplacement:
    """Stage a UTC day's replacements, committing each original partition atomically."""

    def __init__(self, writes, row, assert_lease_owned):
        self.writes = writes
        self.symbol = writes.symbol
        self.day = row
        self.archive_started = False
        self.assert_lease_owned = assert_lease_owned
        self.pending = {}

    def stage_for(self, start, end):
        """Stage every partition in a fetch, including consecutive minutes."""
        if self.day is not None:
            return self.stage
        if not self.archive_started:
            return None
        originals = self.writes.originals(start, end)
        if any(timedelta(minutes=row.frequency) > end - start for row in originals):
            return None
        return self.stage

    def stage(self, part):
        previous = self.pending.get(part.timestamp)
        # Keep archive fills unless the follow-up verifies. An unconfirmed
        # empty window has no observations to protect.
        if previous is None or (
            previous.ok is not True and (part.ok is True or previous.json_data is None)
        ):
            self.pending[part.timestamp] = part

    def _covers_day(self, start, end):
        cursor = start
        populated = False
        for at, row in sorted(self.pending.items()):
            if at != cursor or (row.json_data is None and row.ok is not True):
                return False
            populated = populated or row.json_data is not None
            cursor += timedelta(minutes=row.frequency)
        return cursor == end and (populated or not self.day.has_trades)

    def commit(self, empty_retries):
        """Replace each partition only after collection finishes successfully."""
        if self.day is not None:
            start = self.day.timestamp
            end = start + timedelta(days=1)
            if self._covers_day(start, end):
                self._replace(start, end, [self.day], self.pending.values())
            else:
                logger.warning(
                    "Keeping %s trades at %s after an incomplete daily retry",
                    self.symbol,
                    start,
                )
        else:
            for start, part in self.pending.items():
                end = start + timedelta(minutes=part.frequency)
                originals = self.writes.originals(start, end)
                if part.json_data is None and (
                    not TradeData.can_store_empty(
                        originals, part.frequency, empty_retries
                    )
                    or part.ok is not True
                ):
                    continue
                if self._replace(start, end, originals, [part]):
                    part.resolve_empty_retry(empty_retries)
        self.pending.clear()

    def _replace(self, start, end, originals, parts):
        try:
            with _locked_originals(
                self.symbol,
                start,
                end,
                originals,
                self.assert_lease_owned,
            ) as locked:
                if locked is None:
                    return False
                Candle.invalidate_from(self.symbol, start, end)
                locked._delete_locked()
                for row in parts:
                    row.save(force_insert=True)
                if self.assert_lease_owned:
                    self.assert_lease_owned()
            return True
        except Exception:
            for row in parts:
                row.discard_uploads()
            raise


@dataclass
class _Repair:
    row: TradeData
    end: datetime
    candles: pd.DataFrame
    saved: dict[FileData, pd.DataFrame]
    failed: set[datetime]
    populated: set[datetime]
    controller: ExchangeREST | None


def _can_repair(symbol, row):
    # Summary-only history cannot establish which minutes were traded.
    fields = symbol.trade_data_fields
    present = {field for field in FileData if row.has_data_frame(field)}
    return bool(fields) and (
        present == set(fields) or not (present or row.json_data or row.uid)
    )


def _plan(symbol, row, end, candles, controller, assert_lease_owned):
    start = row.timestamp
    if not TradeData.reference_covers(symbol, start, end, candles):
        logger.warning("Incomplete candle coverage for %s at %s", symbol, start)
        return None
    saved = {
        field: row.get_data_frame(field)
        if row.has_data_frame(field)
        else pd.DataFrame()
        for field in symbol.trade_data_fields
    }
    totals = [validation_minutes(frame) for frame in saved.values()]
    failed = set()
    if symbol.exchange == Exchange.HYPERLIQUID:
        failed.update(conflicting_tick_minutes(totals))
    mismatches = [
        frame
        for frame in totals
        if TradeData.compare_candles(symbol, frame, candles).ok is not True
    ]
    if not mismatches and not failed:
        _commit(symbol, row, end, candles, assert_lease_owned)
        return None

    failed.update(_failed_minutes(symbol, mismatches, candles))
    if not failed:
        logger.warning(
            "Cannot verify %s trades at %s from the available candles", symbol, start
        )
        return None

    populated = {at for frame in totals for at in frame.index if at in failed}
    return _Repair(row, end, candles, saved, failed, populated, controller)


def _archive_patches(symbol, plan, frames):
    """Use verified archive minutes first. A follow-up only supplies the rest."""
    start = plan.row.timestamp
    parts = [frames[at] for at in sorted(frames) if start <= at < plan.end]
    trades = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    reference = plan.candles.loc[plan.candles.index.isin(plan.failed)]
    totals = validation_minutes(trades)
    missing = _failed_minutes(symbol, [totals], reference)
    if missing and len(trades):
        trades = trades.loc[~trades.timestamp.dt.floor("min").isin(missing)]
    patch = (
        TradePartition(aggregated=trades)
        if symbol.exchange == Exchange.BINANCE_FUTURES
        else TradePartition(raw=trades)
    )
    return [patch.prepare(symbol, start, plan.end)], missing, set(totals.index)


def _repair(symbol, plan, assert_lease_owned, empty_retries, frames=None):
    row, end = plan.row, plan.end
    start = row.timestamp
    candles, failed, saved = plan.candles, plan.failed, plan.saved
    replacements, missing = [], failed
    if frames is not None:
        replacements, missing, archived = _archive_patches(symbol, plan, frames)
    if missing:
        controller = plan.controller
        patches = controller.retry_minutes(missing, candles) if controller else None
        if patches is None:
            if frames is not None:
                empty_retries.update(plan.populated - archived)
            logger.warning(
                "No replacement trades available for %s at %s", symbol, start
            )
            return
        replacements.extend(patches)

    observed = set()
    for patch in replacements:
        frame = patch.validation_frame
        if len(frame):
            observed.update(frame.timestamp.dt.floor("min"))
    lost = plan.populated - observed
    if lost:
        empty_retries.update(lost)
        return
    for minute in failed - observed:
        if not has_zero_trade_candle(
            symbol.exchange, candles, minute, minute + timedelta(minutes=1)
        ):
            logger.warning(
                "Preserving %s trades after an empty retry at %s", symbol, minute
            )
            return

    merged, uid = _merge(row, saved, replacements, failed)
    repaired = [validation_minutes(frame) for frame in merged if frame is not None]
    if (
        symbol.exchange == Exchange.HYPERLIQUID and conflicting_tick_minutes(repaired)
    ) or any(
        TradeData.compare_candles(symbol, frame, candles).ok is not True
        for frame in repaired
    ):
        logger.warning(
            "Preserving %s trades at %s after an incomplete retry", symbol, start
        )
        return
    _commit(symbol, row, end, candles, assert_lease_owned, merged, uid)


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
                if TradeData.compare_candles(symbol, saved, reference).ok is False or (
                    symbol.exchange == Exchange.BITFINEX
                    and reference.empty
                    and not saved.empty
                ):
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
def _locked_originals(symbol, start, end, originals, assert_lease_owned):
    close_old_task_connections()
    with TradeData.storage_transaction(symbol, assert_lease_owned):
        locked = TradeData.objects.select_for_update().overlapping(
            symbol,
            start,
            end,
            (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
        )
        yield locked if locked.matches_plan(originals) else None


def _commit(symbol, row, end, candles, assert_lease_owned, merged=None, uid=None):
    with _locked_originals(
        symbol, row.timestamp, end, [row], assert_lease_owned
    ) as locked:
        if locked is None:
            return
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
