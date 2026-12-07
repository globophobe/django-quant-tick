from collections.abc import Callable
from datetime import UTC, datetime

import pandas as pd
from django.db import models, transaction
from django.db.models import Q, QuerySet
from django.db.models.fields.json import KeyTextTransform
from django.db.models.functions import Cast
from django.db.models.lookups import GreaterThan, GreaterThanOrEqual, LessThanOrEqual
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame

from quant_tick.constants import Exchange
from quant_tick.lib import (
    get_complete_interval_end,
    get_overlapping_opens,
    normalize_timestamp_data_frame,
    parse_datetime,
    to_decimal_or_none,
    to_utc_datetime,
)

from .base import (
    BigDecimalField,
    JSONField,
    get_model_json_data,
)
from .symbols import Symbol


def native_close_after(timestamp):
    """Use the UTC text index to narrow candidates, then compare actual instants.

    Stored closes use either Z or +00:00. The whole-second prefix admits both
    spellings and fractional seconds; only the typed comparison decides coverage.
    """
    timestamp = parse_datetime(timestamp)
    close = KeyTextTransform("_native_close", "json_data")
    return Q(
        GreaterThanOrEqual(close, timestamp.strftime("%Y-%m-%dT%H:%M:%S")),
        GreaterThan(
            Cast(close, models.DateTimeField()),
            Cast(models.Value(timestamp), models.DateTimeField()),
        ),
        json_data__has_key="_native_close",
    )


class ExchangeCandleDataQuerySet(QuerySet):
    """QuerySet helpers for exchange candles."""

    def in_range(
        self,
        symbol: Symbol,
        frequency: int,
        timestamp_from: datetime,
        timestamp_to: datetime,
    ) -> QuerySet:
        return self.filter(
            symbol=symbol,
            frequency=frequency,
            timestamp__gte=timestamp_from,
            timestamp__lt=timestamp_to,
        )


class ExchangeCandleData(models.Model):
    """Exchange candles, not candles aggregated from trade data."""

    symbol = models.ForeignKey(
        "quant_tick.Symbol",
        related_name="exchange_candle_data",
        on_delete=models.CASCADE,
    )
    timestamp = models.DateTimeField(_("timestamp"), db_index=True)
    frequency = models.PositiveIntegerField(_("frequency"), db_index=True)
    open = BigDecimalField(_("open"))
    high = BigDecimalField(_("high"))
    low = BigDecimalField(_("low"))
    close = BigDecimalField(_("close"))
    volume = BigDecimalField(_("volume"), null=True, blank=True)
    notional = BigDecimalField(_("notional"), null=True, blank=True)
    json_data = JSONField(_("json data"), default=dict)
    objects = ExchangeCandleDataQuerySet.as_manager()

    @classmethod
    def write(
        cls,
        symbol: Symbol,
        frequency: int,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data_frame: DataFrame,
        *,
        replace_window: bool = True,
        offset_minutes: int | None = None,
        assert_lease_owned: Callable[[], None] | None = None,
    ) -> None:
        """Replace covered candles, preserving history before provider retention.

        Adapters may set coverage_start on the frame when the requested prefix
        is unavailable. Missing bars inside the covered range are still removed.
        Returned bars before that boundary replace only their observed timestamps.
        An explicit grid replaces entire completed buckets, including old malformed
        opens. Otherwise preserve each observation whose own closing boundary is
        outside the window; native venue candles need not use the epoch grid.
        Gap repairs set replace_window=False to update only returned observations;
        extra fetch context cannot authorize deletion of omitted neighbors. The
        returned rows retain prior read markers and the latest eligible row records
        the new range. Merge only completed-opening coverage that overlaps; a
        pre-retention observation cannot bridge two separately inspected ranges.
        Markers remain readable when a subsequent query ends before the last row.
        Gap reads leave absent observations retryable; the marker does not certify
        holes between stored candles. Completion uses elapsed UTC time, including
        when callers supply local bounds across daylight-saving changes.
        Hyperliquid source tags let completed native intervals replace overlapping
        QuickNode intervals across separate reads, without changing native opens.
        Current native replacement coverage supersedes stored native rows; outside
        it, existing native intervals retain precedence and can hold read markers.
        Paid coverage cannot authorize deleting those retained native observations.
        Persist the reported native close so later retries use the same boundary.
        """
        timestamp_from = parse_datetime(timestamp_from)
        timestamp_to = min(
            parse_datetime(timestamp_to),
            parse_datetime(data_frame.attrs.get("coverage_end", timestamp_to)),
        )
        coverage_start = max(
            timestamp_from,
            parse_datetime(data_frame.attrs.get("coverage_start", timestamp_from)),
        )
        rows = []
        interval = pd.Timedelta(f"{frequency}min")
        sources = data_frame.attrs.get("candle_sources")
        native_closes = data_frame.attrs.get("native_closes", {})
        completed = Q(timestamp__lte=timestamp_to - interval)
        if symbol.exchange == Exchange.HYPERLIQUID:
            completed = (completed & Q(json_data___native_close__isnull=True)) | Q(
                LessThanOrEqual(
                    Cast(
                        KeyTextTransform("_native_close", "json_data"),
                        models.DateTimeField(),
                    ),
                    Cast(models.Value(timestamp_to), models.DateTimeField()),
                )
            )
        if offset_minutes is not None:
            completed = Q(
                timestamp__lt=get_complete_interval_end(
                    timestamp_to, frequency, offset_minutes=offset_minutes
                )
            )
        frame = normalize_timestamp_data_frame(data_frame)
        for row in frame.to_dict("records"):
            timestamp = to_utc_datetime(row["timestamp"])
            if not timestamp_from <= timestamp < timestamp_to:
                continue
            closing = native_closes.get(timestamp, timestamp + interval)
            if closing > timestamp_to:
                continue
            json_data = get_model_json_data(
                row,
                {
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "notional",
                },
            )
            if timestamp in native_closes:
                json_data["_native_close"] = closing.astimezone(UTC).isoformat()
            rows.append(
                cls(
                    symbol=symbol,
                    timestamp=timestamp,
                    frequency=frequency,
                    open=to_decimal_or_none(row["open"]),
                    high=to_decimal_or_none(row["high"]),
                    low=to_decimal_or_none(row["low"]),
                    close=to_decimal_or_none(row["close"]),
                    volume=to_decimal_or_none(row.get("volume")),
                    notional=to_decimal_or_none(row.get("notional")),
                    json_data=json_data,
                )
            )

        if native_closes:
            # A returned correction can shorten the old row's recorded close.
            completed |= Q(
                timestamp__in=[
                    row.timestamp for row in rows if row.timestamp in native_closes
                ]
            )

        with transaction.atomic():
            if assert_lease_owned is not None:
                assert_lease_owned()
            existing = (
                cls.objects.in_range(
                    symbol,
                    frequency,
                    timestamp_from,
                    timestamp_to,
                )
                .filter(completed)
                .filter(
                    Q(timestamp__gte=coverage_start)
                    | Q(
                        timestamp__in=[
                            row.timestamp
                            for row in rows
                            if row.timestamp < coverage_start
                        ]
                    )
                )
            )
            preserved, superseded, retained = set(), set(), []
            native_overlaps = data_frame.attrs.get("native_overlaps", [])
            if symbol.exchange == Exchange.HYPERLIQUID and sources is not None:
                native_start = parse_datetime(
                    data_frame.attrs.get("native_coverage_start", coverage_start)
                )
                # Paid fallback coverage cannot erase retained native observations.
                existing = existing.exclude(
                    Q(timestamp__lt=native_start)
                    & ~Q(
                        timestamp__in=[
                            at for at, source in sources.items() if source == "native"
                        ]
                    )
                    & (
                        Q(
                            json_data___candle_source="native",
                            json_data___candle_source__isnull=False,
                        )
                        | Q(json_data___candle_source__isnull=True, volume__isnull=True)
                    )
                )
            if (
                (rows or native_overlaps)
                and symbol.exchange == Exchange.HYPERLIQUID
                and sources is not None
            ):
                replacing = (
                    existing.filter(
                        timestamp__gte=parse_datetime(
                            data_frame.attrs.get(
                                "native_coverage_start", coverage_start
                            )
                        )
                    )
                    if replace_window
                    else cls.objects.none()
                )
                rows, preserved, superseded, retained = cls._native_overlaps(
                    symbol,
                    frequency,
                    rows,
                    sources,
                    replacing,
                    native_overlaps,
                    native_closes,
                )
                pending = data_frame.attrs.get("native_pending_until", {})
                for row in rows:
                    if (
                        sources[row.timestamp] == "quicknode"
                        and row.timestamp in pending
                    ):
                        row.json_data["_native_pending_until"] = pending[
                            row.timestamp
                        ].isoformat()
            if (
                symbol.exchange == Exchange.HYPERLIQUID
                and sources is not None
                and not replace_window
            ):
                pending = data_frame.attrs.get("native_pending_until", {})
                returned = {row.timestamp for row in rows}
                for row in existing.filter(
                    json_data__has_key="_native_pending_until",
                ).exclude(pk__in=superseded):
                    if (
                        row.timestamp in returned
                        or parse_datetime(row.json_data["_native_pending_until"])
                        > timestamp_to
                    ):
                        continue
                    deadline = pending.get(row.timestamp)
                    if deadline is None:
                        row.json_data.pop("_native_pending_until")
                    else:
                        row.json_data["_native_pending_until"] = deadline.isoformat()
                    retained.append(row)
            if not replace_window:
                existing = existing.filter(
                    timestamp__in=[row.timestamp for row in rows]
                )
            existing = existing.exclude(pk__in=preserved)
            if (rows or retained) and (
                fetched_until := data_frame.attrs.get("fetched_until")
            ):
                fetched_until = min(timestamp_to, parse_datetime(fetched_until))
                fetched_from = max(
                    coverage_start, parse_datetime(data_frame.attrs["fetched_from"])
                )
                ranges = [(fetched_from, fetched_until - interval)]
                marked = set()
                previous = list(
                    existing.values_list(
                        "timestamp",
                        "json_data___fetched_from",
                        "json_data___fetched_until",
                    )
                )
                previous.extend(
                    (
                        row.timestamp,
                        row.json_data.get("_fetched_from"),
                        row.json_data.get("_fetched_until"),
                    )
                    for row in retained
                )
                for timestamp, lower, upper in previous:
                    if lower and upper:
                        marked.add(timestamp)
                        ranges.append(
                            (parse_datetime(lower), parse_datetime(upper) - interval)
                        )
                merged = []
                for lower, upper in sorted(ranges):
                    if upper < lower:
                        continue
                    if merged and lower <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
                    else:
                        merged.append((lower, upper))
                for lower, upper in merged:
                    eligible = [
                        row
                        for row in [*rows, *retained]
                        if lower <= row.timestamp <= upper
                        or row.pk is not None
                        and row.timestamp < lower < row.coverage_end()
                    ]
                    if not eligible:
                        continue
                    latest = max(eligible, key=lambda row: row.timestamp)
                    for row in eligible:
                        if row is latest or row.timestamp in marked:
                            row.json_data["_fetched_from"] = lower.isoformat()
                            row.json_data["_fetched_until"] = (
                                upper + interval
                            ).isoformat()
                cls.objects.bulk_update(retained, ["json_data"])
            existing.delete()
            cls.objects.filter(pk__in=superseded).delete()
            cls.objects.bulk_create(rows)

    @classmethod
    def _native_overlaps(
        cls, symbol, frequency, rows, sources, replacing, native_overlaps, native_closes
    ):
        """Check only neighboring intervals not superseded by this native retry."""
        interval = pd.Timedelta(minutes=frequency)
        bounds = []
        for at in sorted({row.timestamp for row in rows} | set(native_overlaps)):
            lower, upper = (
                at - interval,
                max(at + interval, native_closes.get(at, at + interval)),
            )
            if bounds and lower <= bounds[-1][1]:
                bounds[-1] = bounds[-1][0], max(upper, bounds[-1][1])
            else:
                bounds.append((lower, upper))
        near = Q(timestamp__in=native_overlaps)
        for lower, upper in bounds:
            near |= Q(timestamp__gte=lower, timestamp__lte=upper)
            near |= Q(
                native_close_after(lower + interval),
                timestamp__lt=upper,
            )
        existing = (
            cls.objects.filter(near, symbol=symbol, frequency=frequency)
            .exclude(pk__in=replacing.values("pk"))
            .only("pk", "timestamp", "frequency", "volume", "json_data")
        )

        def buckets(at, closing=None):
            return set(get_overlapping_opens(at, closing or at + interval, frequency))

        native = {
            bucket
            for at in native_overlaps
            for bucket in buckets(at, native_closes.get(at))
        }
        fallback = set()
        for row in rows:
            source = sources[row.timestamp]
            row.json_data["_candle_source"] = source
            if source == "native":
                native.update(buckets(row.timestamp, native_closes.get(row.timestamp)))
            else:
                fallback.add(row.timestamp)
        occupied, preserved, superseded, retained = set(), set(), set(), []
        for row in existing:
            source = row.json_data.get("_candle_source")
            # Older Hyperliquid rows have no source tag: its native response
            # has no quote turnover, while QuickNode reconstruction supplies it.
            is_native = source == "native" or source is None and row.volume is None
            if is_native:
                covered = buckets(row.timestamp, row.json_data.get("_native_close"))
                occupied.update(covered)
                if covered & fallback or row.timestamp in native_overlaps:
                    preserved.add(row.pk)
                    retained.append(row)
            elif row.timestamp in native:
                superseded.add(row.pk)
        rows = [
            row
            for row in rows
            if row.json_data["_candle_source"] == "native"
            or row.timestamp not in occupied
        ]
        return rows, preserved, superseded, retained

    def coverage_end(self) -> datetime:
        if closing := self.json_data.get("_native_close"):
            return parse_datetime(closing)
        return self.timestamp + pd.Timedelta(f"{self.frequency}min")

    def to_row(
        self,
        *,
        include_volume: bool = True,
        include_notional: bool = True,
    ) -> dict:
        row = {
            "timestamp": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
        }
        if include_volume:
            row["volume"] = self.volume
        if include_notional:
            row["notional"] = self.notional
        if self.json_data:
            row.update(
                {
                    key: value
                    for key, value in self.json_data.items()
                    if key
                    not in (
                        "_fetched_from",
                        "_fetched_until",
                        "_candle_source",
                        "_native_pending_until",
                        "_native_close",
                    )
                }
            )
        return row

    class Meta:
        db_table = "quant_tick_exchange_candle_data"
        ordering = ("timestamp",)
        unique_together = (("symbol", "timestamp", "frequency"),)
        indexes = (
            models.Index(
                "symbol",
                "frequency",
                KeyTextTransform("_native_close", "json_data"),
                condition=Q(json_data__has_key="_native_close"),
                name="exchange_candle_native_close",
            ),
        )
        verbose_name = verbose_name_plural = _("exchange candle data")
