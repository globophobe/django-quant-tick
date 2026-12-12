import datetime
import logging
from collections.abc import Callable
from functools import partial
from itertools import groupby
from pathlib import Path

import pandas as pd
from django.db import transaction
from django.db.models import Count, Q, QuerySet
from django.db.models.functions import TruncHour
from django.utils.translation import gettext_lazy as _

from quant_tick.constants import FileData, Frequency
from quant_tick.lib import (
    get_existing,
    get_min_time,
    has_timestamps,
    iter_timeframe,
    parse_datetime,
)
from quant_tick.models import Candle, CandleCache, Symbol, TradeData
from quant_tick.models.trades import (
    upload_aggregated_data_to,
    upload_filtered_data_to,
    upload_raw_data_to,
)
from quant_tick.services.trade_compaction import TradeCompactor
from quant_tick.services.trade_coverage import has_matching_trade_coverage

logger = logging.getLogger(__name__)

COMPACT_RECENT_DELAY = pd.Timedelta("2h")


def get_compact_max_timestamp_to(timestamp_to: datetime.datetime) -> datetime.datetime:
    return get_min_time(timestamp_to - COMPACT_RECENT_DELAY, "1h")


def convert_candle_cache_to_daily(
    candle: Candle,
    assert_lease_owned: Callable[[], None] | None = None,
) -> None:
    """Convert candle cache, by minute or hour, to daily.

    Visit only days containing subdaily rows, including old rebuilt days.
    Recheck full-day coverage under the same candle lock as collection before
    replacing the current cache rows. Preserve the earliest history start even
    when a clipped retry extended it without rewriting the terminal checkpoint.
    """
    candidates = (
        CandleCache.objects.filter(candle=candle, frequency__lt=Frequency.DAY)
        .order_by("timestamp")
        .values("timestamp", "frequency")
    )
    for daily_ts_from, rows in groupby(
        candidates.iterator(), key=lambda row: get_min_time(row["timestamp"], "1d")
    ):
        daily_ts_to = daily_ts_from + pd.Timedelta("1d")
        if not has_timestamps(daily_ts_from, daily_ts_to, get_existing(rows)):
            continue
        with transaction.atomic():
            if assert_lease_owned is not None:
                assert_lease_owned()
            Candle.objects.non_polymorphic().select_for_update().only("pk").get(
                pk=candle.pk
            )
            target_cache = CandleCache.objects.filter(
                candle=candle,
                timestamp__gte=daily_ts_from,
                timestamp__lt=daily_ts_to,
                frequency__lt=Frequency.DAY,
            )
            current = list(target_cache.order_by("timestamp"))
            existing = get_existing(
                {"timestamp": row.timestamp, "frequency": row.frequency}
                for row in current
            )
            if not has_timestamps(daily_ts_from, daily_ts_to, existing):
                continue
            daily_cache, _created = CandleCache.objects.get_or_create(
                candle=candle,
                timestamp=daily_ts_from,
                frequency=Frequency.DAY,
            )
            daily_cache.json_data = dict(current[-1].json_data)
            starts = [
                row.json_data["history_from"]
                for row in current
                if row.json_data.get("history_from") is not None
            ]
            if starts:
                daily_cache.json_data["history_from"] = min(map(parse_datetime, starts))
            else:
                daily_cache.json_data.pop("history_from", None)
            daily_cache.save()
            target_cache.delete()
        logger.info(_("Converted {date} to daily").format(date=daily_ts_from.date()))


def convert_trade_data_to_daily(
    symbol: Symbol,
    timestamp_from: datetime.datetime,
    timestamp_to: datetime.datetime,
    assert_lease_owned: Callable[[], None] | None = None,
) -> None:
    """Convert trade data by minute, or hourly, to daily.

    * Convert any order.
    """
    queryset = TradeData.objects.filter(
        symbol=symbol, frequency__in=(Frequency.MINUTE, Frequency.HOUR)
    )
    trade_data = queryset.filter(
        timestamp__gte=timestamp_from, timestamp__lte=timestamp_to
    )
    if trade_data.exists():
        first = trade_data.first()
        last = trade_data.last()
        min_timestamp_from = first.timestamp
        timestamp_from = max(timestamp_from, min_timestamp_from)
        max_timestamp_to = last.timestamp + pd.Timedelta(f"{last.frequency}min")
        timestamp_to = min(timestamp_to, max_timestamp_to)
        for daily_ts_from, daily_ts_to in iter_timeframe(
            timestamp_from, timestamp_to, value="1d", reverse=True
        ):
            # First, convert any complete hours of minute data to hourly.
            minute_trade_data = queryset.filter(
                timestamp__gte=daily_ts_from,
                timestamp__lt=daily_ts_to,
                frequency=Frequency.MINUTE,
            )
            if minute_trade_data.exists():
                complete_hours = (
                    minute_trade_data.annotate(hour=TruncHour("timestamp"))
                    .values("hour")
                    .annotate(count=Count("id"))
                    .filter(count=Frequency.HOUR)
                    .order_by("-hour")
                )
                for item in complete_hours:
                    hourly_ts_from = item["hour"]
                    hourly_ts_to = hourly_ts_from + pd.Timedelta("1h")
                    hour_minute_data = minute_trade_data.filter(
                        timestamp__gte=hourly_ts_from,
                        timestamp__lt=hourly_ts_to,
                    )
                    convert_trade_data(
                        symbol,
                        hour_minute_data,
                        hourly_ts_from,
                        hourly_ts_to,
                        assert_lease_owned=assert_lease_owned,
                    )

            # Then, convert hourly to daily if complete.
            hourly_trade_data = queryset.filter(
                timestamp__gte=daily_ts_from,
                timestamp__lt=daily_ts_to,
                frequency=Frequency.HOUR,
            )
            is_complete_day = daily_ts_from == get_min_time(
                daily_ts_from, "1d"
            ) and daily_ts_to == daily_ts_from + pd.Timedelta("1d")
            hourly_values = list(hourly_trade_data.values("timestamp", "frequency"))
            hourly_existing = get_existing(hourly_values)
            if (
                is_complete_day
                and len(hourly_values) == Frequency.DAY // Frequency.HOUR
                and has_timestamps(daily_ts_from, daily_ts_to, hourly_existing)
            ):
                convert_trade_data(
                    symbol,
                    hourly_trade_data,
                    daily_ts_from,
                    daily_ts_to,
                    assert_lease_owned=assert_lease_owned,
                )
    logger.info(f"{symbol!s}: done")


def convert_trade_data(
    symbol: Symbol,
    trade_data: QuerySet,
    timestamp_from: datetime.datetime,
    timestamp_to: datetime.datetime,
    assert_lease_owned: Callable[[], None] | None = None,
) -> None:
    """Compact one complete hour or day from the supplied trade partitions."""
    compactor = TradeCompactor(symbol, trade_data, assert_lease_owned)
    compactor.run(timestamp_from, timestamp_to)


def clean_trade_data_with_non_existing_files(
    symbol: Symbol, timestamp_from: datetime.datetime, timestamp_to: datetime.datetime
) -> None:
    """Clean missing-file rows in the same half-open range as the other passes."""
    logger.info(_("Checking objects with non existent files"))

    fields = symbol.trade_data_fields
    if not fields:
        return

    exclude = Q()
    for f in fields:
        exclude |= Q(**{f: ""})

    trade_data = (
        TradeData.objects.filter(symbol=symbol)
        .exclude(exclude)
        .filter(
            timestamp__gte=timestamp_from,
            timestamp__lt=timestamp_to,
        )
        .only("timestamp", *fields)
    )
    deleted = 0
    total = trade_data.count()
    first_row = trade_data.first()
    next_progress_year = (
        first_row.timestamp.year + 1 if first_row else timestamp_from.year + 1
    )
    for count, obj in enumerate(trade_data):
        row_timestamp = obj.timestamp
        while row_timestamp.year >= next_progress_year:
            logger.info(
                f"{symbol!s}: checked {next_progress_year - 1}, {count}/{total} items, "
                f"deleted {deleted} items"
            )
            next_progress_year += 1

        for field in fields:
            if getattr(obj, field):
                f = getattr(obj, field)
                if not f.storage.exists(f.name):
                    deleted += 1
                    obj.delete()
                    break


def clean_unlinked_trade_data_files(
    symbol: Symbol, timestamp_from: datetime.datetime, timestamp_to: datetime.datetime
) -> None:
    """Remove orphan files after the enclosing database transaction commits.

    A rollback can restore references hidden by an uncommitted replacement, so
    defer both reference discovery and deletion until those references are final.
    """
    transaction.on_commit(
        partial(_clean_unlinked_trade_data_files, symbol, timestamp_from, timestamp_to)
    )


def _clean_unlinked_trade_data_files(
    symbol: Symbol, timestamp_from: datetime.datetime, timestamp_to: datetime.datetime
) -> None:
    """Scan stored day directories even after their last database row was deleted.

    List files before taking the writers' symbol lock, then recheck references
    for the whole day. Current symbol settings do not retire historical files.
    """
    logger.info(_("Checking unlinked trade data files"))
    if timestamp_from >= timestamp_to:
        return
    trade_data = TradeData.objects.filter(symbol=symbol).only(*FileData, "timestamp")
    deleted = 0
    for file_data, upload_to in (
        (FileData.RAW, upload_raw_data_to),
        (FileData.AGGREGATED, upload_aggregated_data_to),
        (FileData.FILTERED, upload_filtered_data_to),
    ):
        dummy = TradeData(
            symbol=symbol, timestamp=timestamp_from, frequency=Frequency.MINUTE
        )
        storage = getattr(dummy, file_data).storage
        parent = Path(upload_to(dummy, "dummy.parquet")).parent.parent
        try:
            directories, _files = storage.listdir(parent)
        except FileNotFoundError:
            continue
        for name in sorted(directories):
            try:
                date = datetime.date.fromisoformat(name)
            except ValueError:
                continue
            start = datetime.datetime.combine(
                date, datetime.time.min, tzinfo=datetime.UTC
            )
            end = start + datetime.timedelta(days=1)
            if start >= timestamp_to or end <= timestamp_from:
                continue
            directory = parent / name
            try:
                _directories, filenames = storage.listdir(directory)
            except FileNotFoundError:
                continue
            with TradeData.storage_transaction(symbol):
                expected_files = {
                    Path(getattr(obj, file_data).name).name
                    for obj in trade_data.exclude(**{file_data: ""}).filter(
                        timestamp__gte=start,
                        timestamp__lt=end,
                    )
                }
                for filename in filenames:
                    if filename not in expected_files:
                        storage.delete(directory / filename)
                        deleted += 1
    logger.info(f"{symbol!s}: deleted {deleted} unlinked trade files")


def _clean_overlapping_trade_data_rows(
    *,
    symbol: Symbol,
    rows: list[TradeData],
    coverage_delta: pd.Timedelta,
    cleanup_frequency: Frequency | tuple[Frequency, ...],
    label: str,
) -> int:
    deleted = 0
    total = len(rows)
    if not rows:
        return deleted

    next_progress_year = rows[0].timestamp.year + 1
    for count, row in enumerate(rows):
        while row.timestamp.year >= next_progress_year:
            logger.info(
                f"{symbol!s}: checked {label} overlap rows {next_progress_year - 1}, "
                f"{count}/{total} items, deleted {deleted} items"
            )
            next_progress_year += 1

        with TradeData.storage_transaction(symbol):
            covering = (
                TradeData.objects.select_for_update()
                .filter(
                    pk=row.pk,
                    symbol=symbol,
                    timestamp=row.timestamp,
                    frequency=row.frequency,
                )
                .first()
            )
            if covering is None or covering.ok is not True:
                continue
            finer = list(
                TradeData.objects.overlapping(
                    symbol,
                    row.timestamp,
                    row.timestamp + coverage_delta,
                    cleanup_frequency,
                )
            )
            if not finer:
                continue
            files = (getattr(covering, field) for field in FileData)
            if any(
                field.name and not field.storage.exists(field.name) for field in files
            ):
                continue
            if any(
                not getattr(covering, field).name
                and any(getattr(item, field).name for item in finer)
                for field in FileData
            ):
                continue
            try:
                if not has_matching_trade_coverage(covering, finer):
                    logger.warning(
                        "Incomplete covering TradeData %s; preserving finer partitions",
                        covering.pk,
                    )
                    continue
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                ArithmeticError,
            ):
                logger.warning(
                    "Cannot verify covering TradeData %s; preserving finer partitions",
                    covering.pk,
                    exc_info=True,
                )
                continue
            deleted += TradeData.objects.cleanup(
                symbol,
                row.timestamp,
                row.timestamp + coverage_delta,
                cleanup_frequency,
            )

    return deleted


def clean_trade_data_overlaps(
    symbol: Symbol, timestamp_from: datetime.datetime, timestamp_to: datetime.datetime
) -> int:
    """Delete finer rows only under validated coverage for every stored file type.

    Recheck the covering row under lock. Covering files must preserve each finer
    file's ordered observations regardless of validation status, as well as its
    verified summary. Fileless coverage must also preserve recorded prices.
    Disjoint hourly and minute summaries combine as one coverage; overlapping
    summaries must agree before deleting either observation.
    """
    logger.info(_("Checking overlapping trade data rows"))

    daily_rows = list(
        TradeData.objects.overlapping(
            symbol, timestamp_from, timestamp_to, Frequency.DAY
        ).only("timestamp", "frequency")
    )
    hourly_rows = list(
        TradeData.objects.overlapping(
            symbol, timestamp_from, timestamp_to, Frequency.HOUR
        ).only("timestamp", "frequency")
    )

    deleted = _clean_overlapping_trade_data_rows(
        symbol=symbol,
        rows=daily_rows,
        coverage_delta=pd.Timedelta("1d"),
        cleanup_frequency=(Frequency.HOUR, Frequency.MINUTE),
        label="daily",
    )
    deleted += _clean_overlapping_trade_data_rows(
        symbol=symbol,
        rows=hourly_rows,
        coverage_delta=pd.Timedelta("1h"),
        cleanup_frequency=Frequency.MINUTE,
        label="hourly",
    )

    if not daily_rows and not hourly_rows:
        logger.info(f"{symbol!s}: no overlapping trade-data rows")
    return deleted
