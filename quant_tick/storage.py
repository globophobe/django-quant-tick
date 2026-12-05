import datetime
import logging
import warnings
from collections.abc import Callable
from decimal import Decimal
from functools import partial
from pathlib import Path

import pandas as pd
from django.db import close_old_connections, transaction
from django.db.models import Count, Q, QuerySet
from django.db.models.functions import TruncDate, TruncHour
from django.utils.translation import gettext_lazy as _

from quant_tick.constants import FileData, Frequency
from quant_tick.lib import (
    aggregate_candle,
    get_existing,
    get_min_time,
    get_next_time,
    has_timestamps,
    is_decimal_close,
    iter_timeframe,
    merge_cache,
)
from quant_tick.lib.cache import _calc_cross_segment_variance
from quant_tick.lib.candles import set_variance_prices, variance_prices
from quant_tick.models import Candle, CandleCache, Symbol, TradeData
from quant_tick.models.trades import (
    upload_aggregated_data_to,
    upload_filtered_data_to,
    upload_raw_data_to,
)

logger = logging.getLogger(__name__)

COMPACT_RECENT_DELAY = pd.Timedelta("2h")


def get_compact_max_timestamp_to(timestamp_to: datetime.datetime) -> datetime.datetime:
    return get_min_time(timestamp_to - COMPACT_RECENT_DELAY, "1h")


def convert_candle_cache_to_daily(
    candle: Candle,
    assert_lease_owned: Callable[[], None] | None = None,
) -> None:
    """Convert candle cache, by minute or hour, to daily.

    Convert from past to present. Recheck full-day coverage under the same
    candle lock as collection before replacing the current cache rows.
    """
    candle_cache = CandleCache.objects.filter(candle=candle)
    last_daily_cache = (
        candle_cache.filter(frequency=Frequency.DAY)
        .only("timestamp")
        .order_by("-timestamp")
        .first()
    )
    if last_daily_cache:
        hourly_or_minute_cache = candle_cache.filter(
            timestamp__lt=last_daily_cache.timestamp, frequency__lt=Frequency.DAY
        )
        unique_dates = (
            hourly_or_minute_cache.annotate(date=TruncDate("timestamp"))
            .values("date")
            .annotate(unique=Count("date"))
        )
        if unique_dates.count() <= 1:
            timestamp_from = last_daily_cache.timestamp
        else:
            timestamp_from = hourly_or_minute_cache.only("timestamp").first().timestamp
    else:
        any_cache = candle_cache.only("timestamp").first()
        if any_cache:
            timestamp_from = any_cache.timestamp
        else:
            timestamp_from = None
    if timestamp_from:
        timestamp_to = candle_cache.only("timestamp").last().timestamp
        for daily_ts_from, daily_ts_to in iter_timeframe(
            get_min_time(timestamp_from, value="1d"),
            get_next_time(timestamp_to, value="1d"),
            value="1d",
        ):
            delta = daily_ts_to - daily_ts_from
            total_minutes = delta.total_seconds() / Frequency.HOUR
            if total_minutes == Frequency.DAY:
                target_cache = CandleCache.objects.filter(
                    candle=candle,
                    timestamp__gte=daily_ts_from,
                    timestamp__lt=daily_ts_to,
                    frequency__lt=Frequency.DAY,
                )
                existing = get_existing(target_cache.values("timestamp", "frequency"))
                if has_timestamps(daily_ts_from, daily_ts_to, existing):
                    with transaction.atomic():
                        if assert_lease_owned is not None:
                            assert_lease_owned()
                        Candle.objects.non_polymorphic().select_for_update().only(
                            "pk"
                        ).get(pk=candle.pk)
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
                        daily_cache.json_data = current[-1].json_data
                        daily_cache.save()
                        target_cache.delete()
                    logger.info(
                        _("Converted {date} to daily").format(date=daily_ts_from.date())
                    )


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
    """Compact stored trades, or complete summaries when no files are stored.

    Each output file must cover all source partitions and match their saved
    totals and each summary's source representation before replacement.
    Rebuild full metrics from complete files; otherwise use complete summaries
    only when no files are present.
    """
    objs = list(trade_data)
    delta = timestamp_to - timestamp_from
    frequency = int(delta.total_seconds() / 60)
    assert frequency in (Frequency.HOUR, Frequency.DAY)
    first = objs[0]

    prepared_files = {}
    candle_df = None
    trade_candles = [
        dict(obj.json_data["candle"])
        for obj in objs
        if obj.json_data is not None and "candle" in obj.json_data
    ]
    for file_data in symbol.trade_data_fields:
        data_frames = {
            obj: obj.get_data_frame(file_data)
            for obj in objs
            if getattr(obj, file_data).name
        }

        if len(data_frames):
            try:
                for obj in objs:
                    payload = (obj.json_data or {}).get("candle")
                    if obj not in data_frames:
                        if (
                            obj.ok is not True
                            or payload is not None
                            or any(getattr(obj, field).name for field in FileData)
                        ):
                            raise ValueError("Incomplete compaction file coverage.")
                        continue
                    summary = _frame_candle(data_frames[obj], obj)
                    totals = _coverage_totals(summary or None)
                    if (payload is not None or obj.ok is True) and not _matching_totals(
                        totals, _coverage_totals(payload)
                    ):
                        raise ValueError("Compaction file differs from saved totals.")
                    if (
                        payload is not None
                        and file_data == obj.get_candle_source_data()
                        and not _matching_candle_metrics(summary, payload)
                    ):
                        raise ValueError(
                            "Compaction file differs from its saved summary."
                        )
            except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
                logger.warning(
                    "Preserving %s source partitions with incomplete trade files",
                    symbol,
                    exc_info=True,
                )
                return
            # Ignore: The behavior of DataFrame concatenation with empty or
            # all-NA entries is deprecated.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                df = pd.concat(data_frames.values())
            if "ticks" in df.columns:
                df["ticks"] = df.ticks.fillna(1)

            key = (
                "notional"
                if file_data in (FileData.RAW, FileData.AGGREGATED)
                else "totalNotional"
            )
            expected = sum(getattr(frame, key).sum() for frame in data_frames.values())
            actual = df[key].sum()
            assert is_decimal_close(expected, actual)

            df.reset_index(inplace=True)
            if len(df):
                prepared_files[file_data] = TradeData.prepare_data(df)
                if file_data in (
                    FileData.RAW,
                    FileData.AGGREGATED,
                    FileData.FILTERED,
                ):
                    candle_df = df

    json_data = None
    # Validated quiet partitions have no candle and contribute zero totals.
    quiet = sum(obj.ok is True and obj.json_data is None for obj in objs)
    if candle_df is not None:
        candle = aggregate_candle(
            candle_df,
            min_volume_exponent=1,
            min_notional_exponent=1,
        )
        json_data = {"candle": candle}
    elif trade_candles:
        if len(trade_candles) + quiet != len(objs) or any(
            "realizedVariance" not in candle for candle in trade_candles
        ):
            logger.warning(
                "Preserving %s source partitions with incomplete trade summaries",
                symbol,
            )
            return
        try:
            candle = trade_candles[0]
            for payload in trade_candles[1:]:
                candle = merge_cache(candle, dict(payload))
        except ValueError:
            logger.warning("Preserving %s summaries without variance endpoints", symbol)
            return
        json_data = {"candle": candle}

    validation_states = {obj.ok for obj in objs}
    if False in validation_states:
        validation_state = False
    elif None in validation_states:
        validation_state = None
    else:
        validation_state = True

    target = TradeData(
        symbol=symbol,
        timestamp=first.timestamp,
        uid=first.uid,
        frequency=frequency,
        ok=validation_state,
        json_data=json_data,
    )
    source_state = {
        obj.pk: (
            obj.timestamp,
            obj.frequency,
            obj.uid,
            obj.raw_data.name,
            obj.aggregated_data.name,
            obj.filtered_data.name,
            obj.json_data,
            obj.ok,
        )
        for obj in objs
    }
    target_names = {
        target._meta.get_field(str(file_data)).generate_filename(
            target,
            prepared.name,
        )
        for file_data, prepared in prepared_files.items()
    }
    source_names = {
        getattr(obj, file_data).name
        for obj in objs
        for file_data in FileData
        if getattr(obj, file_data).name
    }
    if target_names & source_names:
        raise RuntimeError("Compacted target file conflicts with a source file.")

    # Reading source files can leave the connection idle long enough to be dropped.
    close_old_connections()
    with TradeData.storage_transaction(symbol, assert_lease_owned):
        locked_objs = list(
            TradeData.objects.select_for_update().filter(pk__in=source_state)
        )
        locked_state = {
            obj.pk: (
                obj.timestamp,
                obj.frequency,
                obj.uid,
                obj.raw_data.name,
                obj.aggregated_data.name,
                obj.filtered_data.name,
                obj.json_data,
                obj.ok,
            )
            for obj in locked_objs
        }
        if locked_state != source_state:
            raise RuntimeError("TradeData changed during compaction.")
        if assert_lease_owned is not None:
            assert_lease_owned()

        target.save(force_insert=True)
        update_fields = []
        for file_data, prepared in prepared_files.items():
            getattr(target, file_data).save(prepared.name, prepared, save=False)
            update_fields.append(str(file_data))
        if assert_lease_owned is not None:
            assert_lease_owned()
        if update_fields:
            target.save(update_fields=update_fields)

        for obj in locked_objs:
            obj._skip_signal = True
            obj.delete()

    logger.info(
        _("Converted {timestamp_from} {timestamp_to} to {frequency}").format(
            timestamp_from=timestamp_from,
            timestamp_to=timestamp_to,
            frequency="daily" if frequency == Frequency.DAY else "hourly",
        )
    )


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


def _coverage_totals(candle: dict | None) -> dict[str, Decimal]:
    fields = ("volume", "notional", "ticks")
    totals = (
        {key: Decimal(str(candle[key])) for key in fields}
        if candle is not None
        else dict.fromkeys(fields, Decimal(0))
    )
    if any(not value.is_finite() for value in totals.values()):
        raise ValueError("Invalid trade coverage totals.")
    return totals


def _matching_totals(actual, expected, *, complete=True):
    # Signed quantities are not monotonic: a larger total cannot prove coverage.
    return all(
        (not complete and 0 <= value <= actual[key])
        or is_decimal_close(actual[key], value)
        for key, value in expected.items()
    )


def _frame_candle(frame, partition):
    if len(frame):
        end = partition.timestamp + pd.Timedelta(minutes=partition.frequency)
        if (
            frame.timestamp.isna().any()
            or not (
                (frame.timestamp >= partition.timestamp) & (frame.timestamp < end)
            ).all()
        ):
            raise ValueError("Trade file timestamps exceed its partition.")
    return (
        aggregate_candle(frame, min_volume_exponent=1, min_notional_exponent=1)
        if len(frame)
        else {}
    )


def _matching_candle_metrics(
    actual,
    expected,
    *,
    complete=True,
    match_open=False,
    match_close=False,
    match_variance_open=False,
    match_variance_close=False,
):
    """Compare observations and both sides of each recorded buy/total metric."""
    actual, expected = dict(actual), dict(expected)
    for metrics in (actual, expected):
        for key in list(metrics):
            if key.startswith("buy"):
                total_key = key[3].lower() + key[4:]
            elif "Buy" in key:
                total_key = key.replace("Buy", "")
            else:
                continue
            if total_key in metrics:
                metrics["sell_" + total_key] = Decimal(
                    str(metrics[total_key])
                ) - Decimal(str(metrics[key]))
    for key in expected:
        if key not in actual:
            if key not in {"varianceOpen", "varianceClose"}:
                return False
            first, last = variance_prices(actual)
            actual[key] = first if key == "varianceOpen" else last
        if key == "timestamp":
            value, observed = pd.Timestamp(actual[key]), pd.Timestamp(expected[key])
            if pd.isna(value) or pd.isna(observed):
                return False
            if value != observed and (complete or match_open or value > observed):
                return False
            continue
        if actual[key] == expected[key]:
            continue
        if actual[key] is None or expected[key] is None:
            if (
                key not in {"varianceOpen", "varianceClose"}
                or complete
                or actual[key] is None
            ):
                return False
            continue
        value, observed = Decimal(str(actual[key])), Decimal(str(expected[key]))
        if value == observed:
            continue
        if key == "realizedVariance" and is_decimal_close(
            value,
            observed,
            epsilon=max(abs(value), abs(observed)) * Decimal("1e-12")
            + Decimal("1e-24"),
        ):
            # Variance is derived through floating-point logs and segment sums.
            continue
        if (
            complete
            or key == "open"
            and match_open
            or key == "close"
            and match_close
            or key == "varianceOpen"
            and match_variance_open
            or key == "varianceClose"
            and match_variance_close
        ):
            return False
        count = (
            "sell_ticks"
            if key.startswith("sell_")
            else "buyTicks"
            if key.startswith("buy") or "Buy" in key
            else None
        )
        if (
            count in expected
            and count in actual
            and Decimal(str(actual[count])) == Decimal(str(expected[count]))
        ):
            # All trades on this side are present; extra opposite-side trades
            # cannot explain a different side quantity.
            return False
        if key == "high" and value < observed or key == "low" and value > observed:
            return False
        if (
            key not in {"open", "high", "low", "close", "varianceOpen", "varianceClose"}
            and not 0 <= observed <= value
        ):
            return False
    return True


def _matching_summary_coverage(covering, rows):
    totals = _coverage_totals(None)
    candle = (covering.json_data or {}).get("candle") or {}
    reported = _coverage_totals(candle or None)
    complete = _complete_coverage(covering, rows)
    for row in rows:
        if "timestamp" in candle and row.timestamp <= pd.Timestamp(
            candle["timestamp"]
        ) < row.timestamp + pd.Timedelta(minutes=row.frequency):
            observed = (row.json_data or {}).get("candle")
            if (
                not observed
                or "timestamp" in observed
                and pd.Timestamp(observed["timestamp"])
                != pd.Timestamp(candle["timestamp"])
            ):
                return False
        for key, value in _coverage_totals((row.json_data or {}).get("candle")).items():
            totals[key] += value
            # Keep signed inputs visible even when their combined total is positive.
            complete |= value < 0
    # Equal counts leave no additional trades to explain different net quantities.
    complete |= reported["ticks"] == totals["ticks"]
    if not _matching_totals(reported, totals, complete=complete):
        return False
    populated = [row for row in rows if (row.json_data or {}).get("candle") is not None]
    candles = [row.json_data["candle"] for row in populated]
    metrics = {}
    positive_rows = []
    if candles:
        if "timestamp" in candles[0]:
            metrics["timestamp"] = candles[0]["timestamp"]
        for key, item in (("open", candles[0]), ("close", candles[-1])):
            if key in item:
                metrics[key] = item[key]
        for key, aggregate in (("high", max), ("low", min)):
            values = [Decimal(str(item[key])) for item in candles if key in item]
            if values:
                metrics[key] = aggregate(values)
        for key in set().union(*candles) - {
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "varianceOpen",
            "varianceClose",
            "realizedVariance",
        }:
            values = [Decimal(str(item[key])) for item in candles if key in item]
            if len(values) != len(candles):
                return False
            metrics[key] = sum(values, Decimal(0))
        if any("realizedVariance" in item for item in candles):
            if any("realizedVariance" not in item for item in candles):
                return False
            variance = Decimal(0)
            first_positive = last_positive = previous_positive = previous_end = None
            for row in rows:
                if not complete and previous_end != row.timestamp:
                    previous_positive = None
                previous_end = row.timestamp + pd.Timedelta(minutes=row.frequency)
                payload = (row.json_data or {}).get("candle")
                if payload is None:
                    continue
                first, last = variance_prices(payload)
                if first is not None:
                    positive_rows.append(row)
                variance += Decimal(str(payload["realizedVariance"]))
                variance += _calc_cross_segment_variance(previous_positive, first)
                first_positive = first_positive or first
                last_positive = last or last_positive
                previous_positive = last or previous_positive
            metrics["realizedVariance"] = variance
            set_variance_prices(metrics, first_positive, last_positive)
    existing = get_existing(
        {"timestamp": row.timestamp, "frequency": row.frequency} for row in rows
    )
    return _matching_candle_metrics(
        candle,
        metrics,
        complete=complete,
        match_open=bool(populated)
        and (
            "timestamp" in candle
            and "timestamp" in metrics
            and pd.Timestamp(candle["timestamp"]) == pd.Timestamp(metrics["timestamp"])
            or has_timestamps(
                covering.timestamp,
                populated[0].timestamp + pd.Timedelta(minutes=populated[0].frequency),
                existing,
            )
        ),
        match_close=bool(populated)
        and has_timestamps(
            populated[-1].timestamp,
            covering.timestamp + pd.Timedelta(minutes=covering.frequency),
            existing,
        ),
        match_variance_open=bool(positive_rows)
        and has_timestamps(
            get_min_time(pd.Timestamp(candle["timestamp"]), "1min")
            if "timestamp" in candle
            else covering.timestamp,
            positive_rows[0].timestamp
            + pd.Timedelta(minutes=positive_rows[0].frequency),
            existing,
        ),
        match_variance_close=bool(positive_rows)
        and has_timestamps(
            positive_rows[-1].timestamp,
            covering.timestamp + pd.Timedelta(minutes=covering.frequency),
            existing,
        ),
    )


def _complete_coverage(covering, rows):
    return has_timestamps(
        covering.timestamp,
        covering.timestamp + pd.Timedelta(minutes=covering.frequency),
        get_existing(
            {"timestamp": row.timestamp, "frequency": row.frequency} for row in rows
        ),
    )


def _matching_trade_observations(actual, expected):
    """Preserve ordered observations, ignoring partition-local row identifiers."""
    if len(actual) != len(expected):
        return False
    frames = [frame.reset_index(drop=True).copy() for frame in (actual, expected)]
    for frame in frames:
        if "totalTicks" not in frame:
            frame["ticks"] = frame.ticks.fillna(1) if "ticks" in frame else 1
    actual, expected = frames
    columns = [key for key in expected.columns if key not in {"uid", "index", "symbol"}]
    if not set(columns).issubset(actual.columns):
        return False
    actual, expected = actual[columns], expected[columns]
    return (
        (actual.eq(expected) | (actual.isna() & expected.isna()))
        .fillna(False)
        .all()
        .all()
    )


def _has_matching_trade_coverage(covering: TradeData, finer: list[TradeData]) -> bool:
    """Verify finer observations and summaries before discarding their copies.

    Match each file to the same representation. A summary describes its chosen
    candle source; aggregated and raw trades can legitimately have different OHLC.
    """
    totals = _coverage_totals((covering.json_data or {}).get("candle"))
    observed = sorted(
        (
            row
            for row in finer
            if row.ok is True or (row.json_data or {}).get("candle") is not None
        ),
        key=lambda row: (row.timestamp, -row.frequency),
    )
    for row in observed:
        if row.timestamp != get_min_time(row.timestamp, f"{row.frequency}min"):
            return False
        if (row.json_data or {}).get("candle") is None and any(
            getattr(row, field).name for field in FileData
        ):
            return False
    file_coverage = False
    for field in FileData:
        if not getattr(covering, field).name:
            continue
        frame = covering.get_data_frame(field)
        summary = _frame_candle(frame, covering)
        actual = _coverage_totals(summary or None)
        if not _matching_totals(actual, totals):
            return False
        if field == covering.get_candle_source_data() and not _matching_candle_metrics(
            summary, (covering.json_data or {}).get("candle") or {}
        ):
            return False
        for frequency in {row.frequency for row in finer}:
            groups = (
                frame.groupby(
                    frame.timestamp.dt.floor(f"{frequency}min"), sort=False
                ).indices
                if len(frame)
                else {}
            )
            for row in finer:
                if row.frequency != frequency:
                    continue
                subset = frame.iloc[groups.get(row.timestamp, [])]
                if row.ok is True or (row.json_data or {}).get("candle") is not None:
                    candle = (row.json_data or {}).get("candle") or {}
                    summary = _frame_candle(subset, row)
                    if not _matching_totals(
                        _coverage_totals(summary or None),
                        _coverage_totals(candle or None),
                    ):
                        return False
                    source = (
                        row.get_candle_source_data()
                        or covering.get_candle_source_data()
                    )
                    if field == source and not _matching_candle_metrics(
                        summary, candle
                    ):
                        return False
                if getattr(row, field).name and not _matching_trade_observations(
                    subset, row.get_data_frame(field)
                ):
                    return False
        file_coverage = True

    selected, nested = [], {}
    end = covering.timestamp + pd.Timedelta(minutes=covering.frequency)
    for row in observed:
        row_end = row.timestamp + pd.Timedelta(minutes=row.frequency)
        if row.timestamp < covering.timestamp or row_end > end:
            return False
        if selected:
            parent = selected[-1]
            parent_end = parent.timestamp + pd.Timedelta(minutes=parent.frequency)
            if row.timestamp < parent_end:
                if row_end > parent_end:
                    return False
                nested.setdefault(parent.pk, []).append(row)
                continue
        selected.append(row)
    # Files proved every finer interval separately, including signed quantities.
    # Whole-partition totals can legitimately include additional trades elsewhere.
    if file_coverage:
        return True
    for parent in selected:
        children = nested.get(parent.pk, [])
        if children and not _matching_summary_coverage(parent, children):
            return False
    return _matching_summary_coverage(covering, selected)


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
                if not _has_matching_trade_coverage(covering, finer):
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
