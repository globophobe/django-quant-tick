import datetime
import logging
from collections.abc import Callable
from contextlib import contextmanager
from functools import cached_property, partial
from pathlib import Path
from uuid import uuid4

import pandas as pd
from django.apps import apps
from django.db import models, transaction
from django.db.models import Q, QuerySet
from django.db.models.functions import Cast
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame

from quant_tick.constants import Exchange, FileData, Frequency
from quant_tick.lib import (
    aggregate_candle,
    aggregate_candles,
    aggregate_trades,
    filter_by_timestamp,
    get_existing,
    get_min_time,
    has_timestamps,
    iter_window,
    parse_datetime,
    validate_totals,
    volume_filter_with_time_window,
)
from quant_tick.lib.candles import CandleValidation, compare_aggregated_candles
from quant_tick.testing import is_test

from .base import AbstractDataStorage, JSONField
from .symbols import Symbol

logger = logging.getLogger(__name__)


def upload_raw_data_to(instance: "TradeData", filename: str) -> str:
    return instance.upload_path("raw", filename)


def upload_aggregated_data_to(instance: "TradeData", filename: str) -> str:
    return instance.upload_path("aggregated", filename)


def upload_filtered_data_to(instance: "TradeData", filename: str) -> str:
    return instance.upload_path("filtered", filename)


class TradeDataQuerySet(QuerySet):
    """QuerySet helpers for TradeData."""

    def overlapping(
        self,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        frequency: Frequency | tuple[Frequency, ...],
    ) -> QuerySet:
        """Return rows whose coverage overlaps the requested range."""
        if not hasattr(timestamp_from, "resolve_expression"):
            timestamp_from = parse_datetime(timestamp_from).floor("us").to_pydatetime()
        if not hasattr(timestamp_to, "resolve_expression"):
            # PostgreSQL stores microseconds. Round query bounds outward so
            # submicrosecond requests still select the boundary partitions.
            timestamp_to = parse_datetime(timestamp_to).ceil("us").to_pydatetime()
        frequencies = frequency if isinstance(frequency, tuple) else (frequency,)
        query = Q()
        for item in frequencies:
            query |= Q(
                frequency=item,
                timestamp__gt=timestamp_from - pd.Timedelta(f"{int(item)}min"),
                timestamp__lt=timestamp_to,
            )
        return self.filter(symbol=symbol).filter(query)

    def connected_start(self, symbol, timestamp_from, timestamp_to, *, max_gap):
        """Find the available suffix using partition coverage, without file reads."""
        covered_from = timestamp_to
        rows = (
            self.overlapping(
                symbol,
                timestamp_from,
                timestamp_to,
                (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
            )
            .alias(
                covered_until=models.F("timestamp")
                + models.ExpressionWrapper(
                    Cast("frequency", models.IntegerField())
                    * datetime.timedelta(minutes=1),
                    output_field=models.DurationField(),
                )
            )
            .order_by("-covered_until")
            .values_list("timestamp", "frequency")
        )
        for lower, frequency in rows.iterator():
            if lower + datetime.timedelta(minutes=frequency) < covered_from - max_gap:
                break
            covered_from = min(covered_from, lower)
        return max(timestamp_from, covered_from)

    def get_last_uid(self, symbol: Symbol, timestamp: datetime.datetime) -> str:
        """Get the first later non-empty uid for pagination recovery."""
        queryset = self.filter(symbol=symbol, timestamp__gte=timestamp)
        trade_data = queryset.exclude(uid="").order_by("timestamp").first()
        if trade_data:
            return trade_data.uid

    def get_max_timestamp(
        self, symbol: Symbol, timestamp: datetime.datetime
    ) -> datetime.datetime:
        """Clamp to the latest stored TradeData timestamp for the symbol."""
        trade_data = self.filter(symbol=symbol).only("timestamp").last()
        if trade_data and trade_data.timestamp < timestamp:
            return trade_data.timestamp
        return timestamp

    def get_min_timestamp(
        self, symbol: Symbol, timestamp: datetime.datetime
    ) -> datetime.datetime:
        """Clamp to the earliest stored TradeData timestamp for the symbol."""
        trade_data = self.filter(symbol=symbol).only("timestamp").first()
        if trade_data and trade_data.timestamp > timestamp:
            return trade_data.timestamp
        return timestamp

    def has_timestamps(
        self, symbol: Symbol, timestamp_from: datetime, timestamp_to: datetime
    ) -> bool:
        """Whether the symbol has complete TradeData coverage for the range."""
        timestamp_from = parse_datetime(timestamp_from)
        timestamp_to = parse_datetime(timestamp_to)
        trade_data = self.overlapping(
            symbol,
            timestamp_from,
            timestamp_to,
            (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
        )
        existing = get_existing(trade_data.values("timestamp", "frequency"))
        return has_timestamps(timestamp_from, timestamp_to, existing)

    def cleanup(
        self,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        frequency: Frequency | tuple[Frequency, ...],
    ) -> int:
        """Delete overlapping rows; release their files only after commit."""
        with TradeData.storage_transaction(symbol):
            objs = list(
                self.overlapping(symbol, timestamp_from, timestamp_to, frequency)
            )
            for obj in objs:
                obj._skip_signal = True
                obj.delete()
            for obj in objs:
                for file_data in FileData:
                    field = getattr(obj, file_data)
                    if field.name:
                        transaction.on_commit(
                            partial(field.storage.delete, field.name),
                            using=self.db,
                            robust=True,
                        )
        return len(objs)


class TradeData(AbstractDataStorage):
    """Trade data."""

    CANDLE_SOURCE_PRIORITY = (FileData.FILTERED, FileData.AGGREGATED, FileData.RAW)

    symbol = models.ForeignKey(
        "quant_tick.Symbol", related_name="trade_data", on_delete=models.CASCADE
    )
    timestamp = models.DateTimeField(_("timestamp"), db_index=True)
    uid = models.CharField(_("uid"), blank=True, max_length=255)
    frequency = models.PositiveIntegerField(
        _("frequency"),
        choices=[c for c in Frequency.choices if c[0] != Frequency.WEEK],
        db_index=True,
    )
    raw_data = models.FileField(
        _("raw data"), blank=True, max_length=1024, upload_to=upload_raw_data_to
    )
    aggregated_data = models.FileField(
        _("aggregated data"),
        blank=True,
        max_length=1024,
        upload_to=upload_aggregated_data_to,
    )
    filtered_data = models.FileField(
        _("filtered data"),
        blank=True,
        max_length=1024,
        upload_to=upload_filtered_data_to,
    )
    json_data = JSONField(_("json data"), null=True)
    ok = models.BooleanField(_("ok"), null=True, default=False, db_index=True)
    objects = TradeDataQuerySet.as_manager()

    @staticmethod
    @contextmanager
    def storage_transaction(symbol: Symbol, assert_lease_owned=None):
        """Serialize uploads, replacements, compaction and orphan checks per symbol.

        Take task leases before the symbol lock and trade-row locks after it.
        The no-op update also takes a write lock on SQLite, where SELECT FOR
        UPDATE cannot protect an uploaded file awaiting its database commit.
        """
        with transaction.atomic():
            if assert_lease_owned is not None:
                assert_lease_owned()
            Symbol.objects.filter(pk=symbol.pk).update(is_active=models.F("is_active"))
            yield

    @cached_property
    def file_token(self):
        return uuid4().hex

    def upload_path(self, directory: str, filename: str) -> str:
        """Use immutable names with room for full-length symbol identifiers and UUIDs."""
        path = ["test-trades"] if is_test() else ["trades"]
        path += self.symbol.upload_path + [directory, self.timestamp.date().isoformat()]
        timestamp = self.timestamp.time().strftime("%H%M")
        ext = Path(filename).suffix
        path.append(f"{timestamp}-{int(self.frequency)}m-{self.file_token}{ext}")
        return "/".join(path)

    def get_candle_source_data(self) -> str | None:
        """Return the source field of the trade candle."""
        for file_data in self.CANDLE_SOURCE_PRIORITY:
            if self.has_data_frame(file_data):
                return file_data
        return None

    @classmethod
    def write(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        candles: DataFrame,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
        assert_lease_owned: Callable[[], None] | None = None,
    ) -> list["TradeData"]:
        """Write trades, validate them, and invalidate affected candle checkpoints.

        Historical inserts and replacements invalidate processed candle history
        in the same transaction, regardless of the previous validation status.
        Content-preserving storage compaction uses its separate writer.
        Durations and partition boundaries use elapsed UTC time.
        """
        if raw_trades is None and aggregated_trades is None and filtered_trades is None:
            raise ValueError(
                "Either raw_trades, aggregated_trades, or filtered_trades is required."
            )
        return cls._write_range(
            symbol,
            parse_datetime(timestamp_from),
            parse_datetime(timestamp_to),
            candles,
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
            assert_lease_owned=assert_lease_owned,
        )

    @classmethod
    def validate(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        candles: DataFrame,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
    ) -> bool | None:
        """Validate trades against exchange candles without writing TradeData."""
        timestamp_from = parse_datetime(timestamp_from)
        timestamp_to = parse_datetime(timestamp_to)
        if raw_trades is None and aggregated_trades is None and filtered_trades is None:
            raise ValueError(
                "Either raw_trades, aggregated_trades, or filtered_trades is required."
            )
        cls._get_write_frequency(timestamp_from, timestamp_to)
        raw_trades, aggregated_trades, filtered_trades = cls._prepare_partition_data(
            symbol,
            timestamp_from,
            timestamp_to,
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
        )
        return cls._validate_trade_data(
            symbol,
            timestamp_from,
            timestamp_to,
            filter_by_timestamp(candles, timestamp_from, timestamp_to),
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
        )

    @classmethod
    def _get_write_frequency(
        cls,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
    ) -> Frequency:
        delta = timestamp_to - timestamp_from
        if delta <= pd.Timedelta(0):
            raise ValueError("timestamp_to must be after timestamp_from.")
        frequency = delta.total_seconds() / 60
        if frequency > Frequency.DAY:
            raise ValueError("frequency cannot exceed daily.")
        if timestamp_from == get_min_time(
            timestamp_from, "1d"
        ) and timestamp_from == timestamp_to - pd.Timedelta("1d"):
            return Frequency.DAY
        if timestamp_from == get_min_time(
            timestamp_from, "1h"
        ) and timestamp_from == timestamp_to - pd.Timedelta("1h"):
            return Frequency.HOUR
        if timestamp_from != get_min_time(timestamp_from, "1min") or (
            timestamp_to != get_min_time(timestamp_to, "1min")
        ):
            raise ValueError("minimum timestamp boundary is 1 minute.")
        return Frequency.MINUTE

    @classmethod
    def _write_range(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        candles: DataFrame,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
        assert_lease_owned: Callable[[], None] | None = None,
    ) -> list["TradeData"]:
        frequency = cls._get_write_frequency(timestamp_from, timestamp_to)
        if frequency in (Frequency.DAY, Frequency.HOUR):
            return [
                cls._write_partition(
                    symbol,
                    timestamp_from,
                    timestamp_to,
                    frequency,
                    candles,
                    raw_trades=raw_trades,
                    aggregated_trades=aggregated_trades,
                    filtered_trades=filtered_trades,
                    assert_lease_owned=assert_lease_owned,
                )
            ]
        return [
            cls._write_partition(
                symbol,
                ts_from,
                ts_to,
                Frequency.MINUTE,
                candles,
                raw_trades=raw_trades,
                aggregated_trades=aggregated_trades,
                filtered_trades=filtered_trades,
                assert_lease_owned=assert_lease_owned,
            )
            for ts_from, ts_to in iter_window(
                timestamp_from,
                timestamp_to,
                value="1min",
            )
        ]

    @classmethod
    def _write_partition(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        frequency: Frequency,
        candles: DataFrame,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
        assert_lease_owned: Callable[[], None] | None = None,
    ) -> "TradeData":
        raw_trades, aggregated_trades, filtered_trades = cls._prepare_partition_data(
            symbol,
            timestamp_from,
            timestamp_to,
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
        )

        obj = TradeData(symbol=symbol, timestamp=timestamp_from, frequency=frequency)
        try:
            with cls.storage_transaction(symbol, assert_lease_owned):
                # Warmup eligibility depends on history before this replacement.
                # Cache invalidation rolls back with any failed trade write.
                apps.get_model("quant_tick", "Candle").invalidate_from(
                    symbol, timestamp_from, timestamp_to
                )
                cls.objects.cleanup(
                    symbol,
                    timestamp_from,
                    timestamp_to,
                    (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
                )
                saved = cls._save_trade_data(
                    obj,
                    filter_by_timestamp(candles, timestamp_from, timestamp_to),
                    raw_trades=raw_trades,
                    aggregated_trades=aggregated_trades,
                    filtered_trades=filtered_trades,
                )
                return saved
        except Exception:
            for file_data in FileData:
                field = getattr(obj, file_data)
                if field.name and field._committed:
                    try:
                        field.storage.delete(field.name)
                    except Exception:
                        logger.exception("Stored file cleanup failed: %s", field.name)
            raise

    @classmethod
    def _prepare_partition_data(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
    ) -> tuple[DataFrame | None, DataFrame | None, DataFrame | None]:
        raw_trades = cls._filter_frame(raw_trades, timestamp_from, timestamp_to)
        aggregated_trades = cls._filter_frame(
            aggregated_trades,
            timestamp_from,
            timestamp_to,
        )
        filtered_trades = cls._filter_frame(
            filtered_trades,
            timestamp_from,
            timestamp_to,
        )
        raw_trades, aggregated_trades, filtered_trades = cls._prepare_trade_data(
            symbol,
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
        )
        validate_totals(
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
        )
        return raw_trades, aggregated_trades, filtered_trades

    @staticmethod
    def _filter_frame(
        data: DataFrame | None,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
    ) -> DataFrame | None:
        if data is None:
            return None
        return filter_by_timestamp(data, timestamp_from, timestamp_to)

    @classmethod
    def _prepare_trade_data(
        cls,
        symbol: Symbol,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
    ) -> tuple[DataFrame | None, DataFrame | None, DataFrame | None]:
        if raw_trades is not None and len(raw_trades):
            if aggregated_trades is None and (
                symbol.save_aggregated or symbol.significant_trade_filter
            ):
                aggregated_trades = aggregate_trades(raw_trades)
            if symbol.significant_trade_filter and filtered_trades is None:
                filtered_trades = volume_filter_with_time_window(
                    aggregated_trades,
                    min_volume=symbol.significant_trade_filter,
                )

        if (
            aggregated_trades is not None
            and len(aggregated_trades)
            and symbol.significant_trade_filter
            and filtered_trades is None
        ):
            filtered_trades = volume_filter_with_time_window(
                aggregated_trades,
                min_volume=symbol.significant_trade_filter,
            )

        return raw_trades, aggregated_trades, filtered_trades

    @classmethod
    def _save_trade_data(
        cls,
        obj: "TradeData",
        candles: DataFrame,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
    ) -> "TradeData":
        """Populate and save one TradeData row."""
        uid = ""
        json_data = None
        raw_data = None
        aggregated_data = None
        filtered_data = None

        if raw_trades is not None and len(raw_trades):
            uid = raw_trades.iloc[0].uid
            if obj.symbol.save_raw:
                raw_data = cls.prepare_data(raw_trades)

        if aggregated_trades is not None and len(aggregated_trades):
            if not uid:
                uid = aggregated_trades.iloc[0].uid
            if obj.symbol.save_aggregated:
                aggregated_data = cls.prepare_data(aggregated_trades)

        if filtered_trades is not None and len(filtered_trades):
            if not uid:
                uid = filtered_trades.iloc[0].uid
            if obj.symbol.significant_trade_filter:
                filtered_data = cls.prepare_data(filtered_trades)

        validation = cls._get_validation_frame(
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
        )

        aggregated_candles = pd.DataFrame([])
        if validation is not None and len(validation):
            timestamp_to = obj.timestamp + pd.Timedelta(f"{obj.frequency}min")
            aggregated_candles = aggregate_candles(
                validation,
                obj.timestamp,
                timestamp_to,
            )
            json_data = {"candle": aggregate_candle(validation)}

        ok = cls.compare_candles(obj.symbol, aggregated_candles, candles).ok
        with transaction.atomic():
            obj.uid = uid
            obj.json_data = json_data
            obj.raw_data = raw_data
            obj.aggregated_data = aggregated_data
            obj.filtered_data = filtered_data
            obj.ok = ok
            obj.save()
        return obj

    @staticmethod
    def _get_validation_frame(
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
    ) -> DataFrame | None:
        if filtered_trades is not None:
            return filtered_trades
        if aggregated_trades is not None:
            return aggregated_trades
        return raw_trades

    @classmethod
    def _validate_trade_data(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        candles: DataFrame,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
    ) -> bool | None:
        validation = cls._get_validation_frame(
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
        )
        aggregated_candles = pd.DataFrame([])
        if validation is not None and len(validation):
            aggregated_candles = aggregate_candles(
                validation,
                timestamp_from,
                timestamp_to,
            )
        return cls.compare_candles(symbol, aggregated_candles, candles).ok

    @staticmethod
    def compare_candles(
        symbol: Symbol,
        aggregated_candles: DataFrame,
        exchange_candles: DataFrame,
    ) -> CandleValidation:
        """Compare trade-derived candles using the venue's validation policy.

        ``False`` reports a quantity or reported trade-count mismatch.
        For Binance futures' known aggregate-boundary limitation, see
        ``quant_tick.exchanges.binance_futures.base.BinanceFuturesMixin``.
        """
        return compare_aggregated_candles(
            aggregated_candles,
            exchange_candles,
            missing_candles_are_zero=symbol.exchange == Exchange.BITFINEX,
            # Bybit truncates BTC turnover per trade. Compare native USD contracts.
            volume_only=symbol.exchange == Exchange.BYBIT_INVERSE,
        )

    class Meta:
        db_table = "quant_tick_trade_data"
        ordering = ("timestamp",)
        unique_together = (("symbol", "timestamp", "frequency"),)
        verbose_name = verbose_name_plural = _("trade data")
