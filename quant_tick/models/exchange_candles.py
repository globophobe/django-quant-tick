from collections.abc import Callable
from datetime import UTC, datetime

import pandas as pd
from django.db import models, transaction
from django.db.models import Q, QuerySet
from django.db.models.fields.json import KeyTextTransform
from django.db.models.functions import Cast
from django.db.models.lookups import LessThanOrEqual
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame

from quant_tick.constants import Exchange
from quant_tick.lib import (
    get_complete_interval_end,
    normalize_timestamp_data_frame,
    parse_datetime,
    to_decimal_or_none,
    to_utc_datetime,
)
from quant_tick.services.hyperliquid_candles import (
    HyperliquidCandleReconciler,
    Reconciliation,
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
        """Save returned candles that open in the request and close by the covered end.

        Ordinary gap fetches update observed opens. A retry (replace_window=True)
        also removes missing candles where the provider could have returned them.
        If the provider omits coverage_start, coverage begins at the request start.
        Either fetch can displace a fallback that overlaps a native candle.
        """
        requested_start = parse_datetime(timestamp_from)
        requested_end = parse_datetime(timestamp_to)
        attrs = data_frame.attrs
        coverage_start = max(
            requested_start,
            parse_datetime(attrs.get("coverage_start", requested_start)),
        )
        coverage_end = min(
            requested_end, parse_datetime(attrs.get("coverage_end", requested_end))
        )
        rows_to_save = cls._completed_observations(
            symbol, frequency, requested_start, coverage_end, data_frame
        )
        completed = cls._stored_candles_closed_by(
            coverage_end, symbol.exchange, frequency, offset_minutes
        )
        if native_closes := attrs.get("native_closes"):
            # A returned correction can shorten the old row's recorded close.
            completed |= Q(
                timestamp__in=[
                    row.timestamp
                    for row in rows_to_save
                    if row.timestamp in native_closes
                ]
            )

        with transaction.atomic():
            if assert_lease_owned is not None:
                assert_lease_owned()
            # A provider can return individual candles older than its retention cutoff.
            observed_before_coverage = [
                row.timestamp for row in rows_to_save if row.timestamp < coverage_start
            ]
            covered_rows = cls.objects.in_range(
                symbol, frequency, requested_start, coverage_end
            ).filter(
                completed,
                Q(timestamp__gte=coverage_start)
                | Q(timestamp__in=observed_before_coverage),
            )
            if (
                symbol.exchange == Exchange.HYPERLIQUID
                and attrs.get("candle_sources") is not None
            ):
                reconciler = HyperliquidCandleReconciler(
                    cls.objects.filter(symbol=symbol, frequency=frequency),
                    frequency,
                    attrs,
                    coverage_start,
                    coverage_end,
                    replace_window=replace_window,
                )
                plan = reconciler.reconcile(rows_to_save, covered_rows)
            else:
                plan = Reconciliation(rows_to_save, covered_rows)

            rows_to_replace = plan.replaceable
            if not replace_window:
                # Gap fetches include neighbors for context, so omissions can be incidental.
                rows_to_replace = rows_to_replace.filter(
                    timestamp__in=[row.timestamp for row in plan.incoming]
                )
            cls._merge_fetch_markers(
                rows_to_replace,
                plan.incoming,
                plan.retained,
                attrs,
                coverage_start,
                coverage_end,
                frequency,
            )
            rows_to_replace.delete()
            cls.objects.filter(pk__in=plan.fallback_ids).delete()
            cls.objects.bulk_create(plan.incoming)

    @classmethod
    def _completed_observations(
        cls, symbol, frequency, requested_start, coverage_end, data_frame
    ):
        interval = pd.Timedelta(f"{frequency}min")
        native_closes = data_frame.attrs.get("native_closes", {})
        rows = []
        frame = normalize_timestamp_data_frame(data_frame)
        for row in frame.to_dict("records"):
            timestamp = to_utc_datetime(row["timestamp"])
            if not requested_start <= timestamp < coverage_end:
                continue
            closing = native_closes.get(timestamp, timestamp + interval)
            if closing > coverage_end:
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
        return rows

    @staticmethod
    def _stored_candles_closed_by(end, exchange, frequency, offset_minutes):
        if offset_minutes is not None:
            # Resampled candles replace whole completed buckets, including off-grid opens.
            return Q(
                timestamp__lt=get_complete_interval_end(
                    end, frequency, offset_minutes=offset_minutes
                )
            )
        nominal_close = Q(timestamp__lte=end - pd.Timedelta(f"{frequency}min"))
        if exchange == Exchange.HYPERLIQUID:
            return (nominal_close & Q(json_data___native_close__isnull=True)) | Q(
                LessThanOrEqual(
                    Cast(
                        KeyTextTransform("_native_close", "json_data"),
                        models.DateTimeField(),
                    ),
                    Cast(models.Value(end), models.DateTimeField()),
                )
            )
        return nominal_close

    @classmethod
    def _merge_fetch_markers(
        cls,
        rows_to_replace,
        rows,
        retained,
        attrs,
        coverage_start,
        coverage_end,
        frequency,
    ):
        """Keep the latest eligible row and earlier marker rows marked for each range.

        Two fetch windows can overlap in time without sharing a completed open.
        """
        if not (rows or retained) or not attrs.get("fetched_until"):
            return
        interval = pd.Timedelta(f"{frequency}min")
        fetched_from = max(coverage_start, parse_datetime(attrs["fetched_from"]))
        fetched_until = min(coverage_end, parse_datetime(attrs["fetched_until"]))
        ranges = [(fetched_from, fetched_until - interval)]
        marked = set()
        previous = list(
            rows_to_replace.values_list(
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
                ranges.append((parse_datetime(lower), parse_datetime(upper) - interval))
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
                    row.json_data["_fetched_until"] = (upper + interval).isoformat()
        cls.objects.bulk_update(retained, ["json_data"])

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
