from collections.abc import Callable
from datetime import datetime

import pandas as pd
from django.db import models, transaction
from django.db.models import Q, QuerySet
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame

from quant_tick.lib import (
    get_complete_interval_end,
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
        """
        timestamp_from = parse_datetime(timestamp_from)
        timestamp_to = parse_datetime(timestamp_to)
        coverage_start = max(
            timestamp_from,
            parse_datetime(data_frame.attrs.get("coverage_start", timestamp_from)),
        )
        rows = []
        interval = pd.Timedelta(f"{frequency}min")
        completed = Q(timestamp__lte=timestamp_to - interval)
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
            if timestamp + interval > timestamp_to:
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
            if not replace_window:
                existing = existing.filter(
                    timestamp__in=[row.timestamp for row in rows]
                )
            if rows and (fetched_until := data_frame.attrs.get("fetched_until")):
                fetched_from = max(coverage_start, data_frame.attrs["fetched_from"])
                ranges = [(fetched_from, fetched_until - interval)]
                marked = set()
                for timestamp, lower, upper in existing.values_list(
                    "timestamp", "json_data___fetched_from", "json_data___fetched_until"
                ):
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
                    eligible = [row for row in rows if lower <= row.timestamp <= upper]
                    if not eligible:
                        continue
                    latest = max(eligible, key=lambda row: row.timestamp)
                    for row in eligible:
                        if row is latest or row.timestamp in marked:
                            row.json_data["_fetched_from"] = lower.isoformat()
                            row.json_data["_fetched_until"] = (
                                upper + interval
                            ).isoformat()
            existing.delete()
            cls.objects.bulk_create(rows)

    def coverage_end(self) -> datetime:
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
                    if key not in ("_fetched_from", "_fetched_until")
                }
            )
        return row

    class Meta:
        db_table = "quant_tick_exchange_candle_data"
        ordering = ("timestamp",)
        unique_together = (("symbol", "timestamp", "frequency"),)
        verbose_name = verbose_name_plural = _("exchange candle data")
