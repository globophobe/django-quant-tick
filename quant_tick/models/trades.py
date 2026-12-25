import datetime
import logging
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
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
    filter_by_timestamp,
    get_existing,
    get_min_time,
    has_timestamps,
    has_zero_trade_candle,
    iter_window,
    parse_datetime,
)
from quant_tick.lib.candles import (
    CandleValidation,
    compare_aggregated_candles,
    conflicting_tick_minutes,
    validation_minutes,
)
from quant_tick.lib.trade_partition import TradePartition
from quant_tick.services.trade_coverage import TradeWritePlan, source_snapshot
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

    def connected_end(self, symbol, timestamp_from, timestamp_to, *, max_gap):
        """Find how far a repair can advance before the first excessive gap."""
        rows = self.overlapping(
            symbol,
            timestamp_from,
            timestamp_to,
            (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
        ).order_by("timestamp")
        covered_until = timestamp_from
        for lower, frequency in rows.values_list("timestamp", "frequency").iterator():
            if lower > covered_until + max_gap:
                break
            upper = lower + datetime.timedelta(minutes=frequency)
            covered_until = max(covered_until, upper)
        if covered_until + max_gap >= timestamp_to:
            return timestamp_to
        return covered_until

    def get_last_uid(self, symbol: Symbol, timestamp: datetime.datetime) -> str:
        """Find the first nonempty trade ID at or after the pagination boundary."""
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
        """Delete entire overlapping rows and release their files only after commit."""
        with TradeData.storage_transaction(symbol):
            return self.overlapping(
                symbol, timestamp_from, timestamp_to, frequency
            )._delete_locked()

    def _delete_locked(self) -> int:
        """Delete this selection inside the caller's symbol storage transaction."""
        objs = list(self)
        for obj in objs:
            obj._skip_signal = True
            obj.delete()
            for file_data in FileData:
                field = getattr(obj, file_data)
                if field.name:
                    transaction.on_commit(
                        partial(field.storage.delete, field.name),
                        using=self.db,
                        robust=True,
                    )
        return len(objs)

    def matches_plan(self, originals) -> bool:
        """Under the storage lock, compare the exact rows about to be deleted.

        An empty plan requires a gap, even if an intervening write failed
        validation. Reuse this queryset's cached rows for deletion.
        """
        return source_snapshot(self) == source_snapshot(originals)


class TradeData(AbstractDataStorage):
    """One minute, hour or day of trades for a symbol.

    The validation result (ok) is True for a match, False for a mismatch
    and None when verification is unavailable. It guides trade retries.
    Candle generation can use trades in all three states.
    """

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
    def storage_transaction(symbol: Symbol, assert_lease_owned=None, *, uploads=()):
        """Serialize uploads, replacements, compaction and orphan checks per symbol.

        Take task leases before the symbol lock and trade-row locks after it.
        The no-op update also takes a write lock on SQLite, where SELECT FOR
        UPDATE cannot protect an uploaded file awaiting its database commit.

        Pass only new, unsaved rows in uploads. Discard their files on failure
        before commit, including partial uploads during a failed save.
        """
        with ExitStack() as cleanup, transaction.atomic():
            if assert_lease_owned is not None:
                assert_lease_owned()
            Symbol.objects.filter(pk=symbol.pk).update(is_active=models.F("is_active"))
            for row in uploads:
                cleanup.callback(row.discard_uploads)
            yield
            # A lost COMMIT reply can still mean the rows reference these files.
            cleanup.pop_all()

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

    @property
    def has_trades(self) -> bool:
        """Stored observations include zero-quantity fills and summary-only rows."""
        return bool(self.json_data or self.uid or self.get_candle_source_data())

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
        protect_empty: bool = False,
        preserve_minutes: bool = False,
        plan: TradeWritePlan | None = None,
        empty_retries: set[datetime.datetime] | None = None,
        stage: Callable[["TradeData"], None] | None = None,
        assert_lease_owned: Callable[[], None] | None = None,
    ) -> list["TradeData"]:
        """Replace trade coverage and invalidate dependent candles per partition.

        Use whole minutes and at most one day per call. A single aligned UTC
        hour or day forms one partition. Other ranges split into minutes.
        A collection plan keeps retryable minutes independent and skips writes
        where the original coverage has changed since planning.
        Collectors can record missing populated minutes in empty_retries.

        Each partition write and its invalidation share a transaction. Unless
        the caller wraps the range in a transaction, earlier writes can
        survive a later failure.

        A write removes whole overlapping partitions. When retrying compacted
        history, request the entire affected hour or day. Collectors set
        protect_empty to keep saved observations on empty responses.
        Unverified Phoenix fills cannot displace existing observations.
        Retries can stage encoded rows for atomic replacement.
        """
        trades = TradePartition(raw_trades, aggregated_trades, filtered_trades)
        trades.require_frames()
        start = parse_datetime(timestamp_from)
        end = parse_datetime(timestamp_to)
        frequency = cls._get_write_frequency(start, end)
        if frequency == Frequency.HOUR:
            if plan is not None:
                preserve_minutes = any(
                    row.frequency == Frequency.MINUTE
                    for row in plan.originals(start, end)
                )
            elif preserve_minutes:
                preserve_minutes = cls.objects.overlapping(
                    symbol, start, end, Frequency.MINUTE
                ).exists()
            if preserve_minutes:
                frequency = Frequency.MINUTE
        windows = (
            iter_window(start, end, value="1min")
            if frequency == Frequency.MINUTE
            else [(start, end)]
        )
        written = []
        for lower, upper in windows:
            row = cls.write_partition(
                symbol,
                lower,
                upper,
                frequency,
                candles,
                trades,
                protect_empty=protect_empty,
                plan=plan,
                empty_retries=empty_retries,
                stage=stage,
                assert_lease_owned=assert_lease_owned,
            )
            if row is not None:
                row.resolve_empty_retry(empty_retries)
                written.append(row)
        return written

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
        trades = TradePartition(raw_trades, aggregated_trades, filtered_trades)
        _, ok = cls.prepare_and_validate(
            symbol, timestamp_from, timestamp_to, candles, trades
        )
        return ok

    @classmethod
    def prepare_and_validate(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        candles: DataFrame,
        trades: TradePartition,
    ) -> tuple[TradePartition, bool | None]:
        """Return the same frames used for validation so collectors can reuse them."""
        start = parse_datetime(timestamp_from)
        end = parse_datetime(timestamp_to)
        trades.require_frames()
        cls._get_write_frequency(start, end)
        prepared = trades.prepare(symbol, start, end)
        totals = cls._validation_totals(symbol, prepared)
        return prepared, cls._validate_minutes(symbol, start, end, candles, totals)

    @staticmethod
    def reference_covers(symbol, start, end, candles) -> bool:
        """Check venue coverage independently of the trades we happened to receive."""
        # Hyperliquid can be sparse. Use the combined native and provider bounds.
        if candles.attrs:
            lower = parse_datetime(candles.attrs.get("coverage_start", start))
            upper = parse_datetime(candles.attrs.get("coverage_end", end))
            if not (lower <= start and end <= upper):
                return False
        # Phoenix fills can have zero base and quote quantities. Even an
        # active minute needs the count to establish that every fill arrived.
        if symbol.exchange == Exchange.PHOENIX and (
            "trades" not in candles or candles.trades.isna().any()
        ):
            return False
        if symbol.exchange in (
            Exchange.BINANCE,
            Exchange.BINANCE_FUTURES,
            Exchange.BYBIT,
            Exchange.BYBIT_LINEAR,
            Exchange.BYBIT_INVERSE,
            Exchange.DERIBIT,
            Exchange.PHOENIX,
        ):
            return has_timestamps(start, end, candles.index)
        return True

    @staticmethod
    def _validation_totals(symbol, prepared: TradePartition) -> list[DataFrame]:
        frames = (prepared.validation_frame,)
        if symbol.exchange == Exchange.HYPERLIQUID and symbol.trade_data_fields:
            # Separate WebSocket payloads can agree on quantity but disagree
            # on the number of fills. Check each file after deriving missing ones.
            supplied = tuple(
                frame
                for frame in prepared.enabled_for(symbol)
                if frame is not None and not frame.empty
            )
            if supplied:
                if len(supplied) != len(symbol.trade_data_fields):
                    return []
                frames = supplied
        return [validation_minutes(frame) for frame in frames]

    @classmethod
    def _validate_minutes(cls, symbol, start, end, candles, totals) -> bool | None:
        if not totals:
            return None
        reference = filter_by_timestamp(candles, start, end)
        if conflicting_tick_minutes(totals):
            return False
        verdicts = {
            cls.compare_candles(symbol, frame, reference).ok for frame in totals
        }
        if False in verdicts:
            return False
        if None in verdicts or not cls.reference_covers(symbol, start, end, reference):
            return None
        return True

    def revalidate_staged(self, candles: DataFrame) -> bool:
        """Recheck an unsaved archive window before downloading any REST trades."""
        end = self.timestamp + datetime.timedelta(minutes=self.frequency)
        verdict = self._validate_minutes(
            self.symbol, self.timestamp, end, candles, self._staged_totals
        )
        if verdict is not None:
            self.ok = verdict
        return self.ok is True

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
    def _verified_empty(cls, symbol, start, end, candles):
        return has_zero_trade_candle(symbol.exchange, candles, start, end) and (
            symbol.exchange == Exchange.BITFINEX
            or has_timestamps(start, end, candles.index)
        )

    @staticmethod
    def can_store_empty(existing, frequency, empty_retries):
        """Keep populated rows, even when a new candle also reports zero trades."""
        allowed = True
        for row in existing:
            if row.has_trades:
                if empty_retries is not None and row.frequency == Frequency.MINUTE:
                    empty_retries.add(row.timestamp)
                allowed = False
            elif row.frequency > frequency:
                allowed = False
        return allowed

    def resolve_empty_retry(self, empty_retries):
        """Clear a preliminary empty result only after a later write succeeds."""
        if empty_retries and self.frequency == Frequency.MINUTE and self.has_trades:
            empty_retries.discard(self.timestamp)

    @classmethod
    def write_partition(
        cls,
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        frequency: Frequency,
        candles: DataFrame,
        trades: TradePartition,
        *,
        assert_lease_owned: Callable[[], None] | None = None,
        source_uid: str | None = None,
        compacted: bool = False,
        protect_empty: bool = False,
        plan: TradeWritePlan | None = None,
        empty_retries: set[datetime.datetime] | None = None,
        stage: Callable[["TradeData"], None] | None = None,
    ) -> "TradeData | None":
        """Replace one complete partition, including dependent candle invalidation.

        A repair supplies the first source ID separately because stored Parquet
        has no UID column. Retain the compactor's extra summary fields when used.
        """
        prepared = trades.prepare(symbol, timestamp_from, timestamp_to)
        obj = cls(
            symbol=symbol,
            timestamp=timestamp_from,
            frequency=frequency,
            uid=prepared.uid if source_uid is None else source_uid,
        )
        frame = prepared.validation_frame
        if len(frame):
            exponent = 1 if compacted else None
            obj.json_data = {
                "candle": aggregate_candle(
                    frame, min_volume_exponent=exponent, min_notional_exponent=exponent
                )
            }
        totals = cls._validation_totals(symbol, prepared)
        obj.ok = cls._validate_minutes(
            symbol, timestamp_from, timestamp_to, candles, totals
        )
        unverified_phoenix = symbol.exchange == Exchange.PHOENIX and obj.ok is not True
        if stage is not None:
            if unverified_phoenix:
                return None
            # A Binance follow-up can still confirm an empty archive window
            # with fresh candles. The batch discards unresolved empty rows.
            if (
                frame.empty
                and symbol.exchange not in (Exchange.BINANCE, Exchange.BINANCE_FUTURES)
                and not cls._verified_empty(
                    symbol, timestamp_from, timestamp_to, candles
                )
            ):
                return None
            obj._prepare_trade_data(prepared)
            if obj.ok is not True:
                obj._staged_totals = totals
            stage(obj)
            return None
        with cls.storage_transaction(symbol, assert_lease_owned, uploads=(obj,)):
            existing = cls.objects.overlapping(
                symbol,
                timestamp_from,
                timestamp_to,
                (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
            )
            if plan is not None:
                originals = plan.originals(timestamp_from, timestamp_to)
                if not existing.matches_plan(originals):
                    return None
            if (protect_empty and frame.empty) or unverified_phoenix:
                if frame.empty and not cls.can_store_empty(
                    existing, frequency, empty_retries
                ):
                    return None
                if unverified_phoenix and existing.exists():
                    logger.warning(
                        "Keeping saved Phoenix trades for %s at %s",
                        symbol,
                        timestamp_from,
                    )
                    return None
            # Evaluate adaptive warmups before replacing the original history.
            apps.get_model("quant_tick", "Candle").invalidate_from(
                symbol, timestamp_from, timestamp_to
            )
            existing._delete_locked()
            obj._prepare_trade_data(prepared)
            obj.save()
            if plan is not None:
                plan.written(obj, originals)
            return obj

    def discard_uploads(self):
        """Release newly uploaded files after their database write rolled back."""
        for file_data in FileData:
            field = getattr(self, file_data)
            if field.name and field._committed:
                try:
                    field.storage.delete(field.name)
                except Exception:
                    logger.exception("Stored file cleanup failed: %s", field.name)

    def _prepare_trade_data(self, prepared: TradePartition) -> None:
        def prepare_file(frame):
            if frame is None or not len(frame):
                return None
            return self.prepare_data(frame)

        enabled = prepared.enabled_for(self.symbol)
        self.raw_data = prepare_file(enabled.raw)
        self.aggregated_data = prepare_file(enabled.aggregated)
        self.filtered_data = prepare_file(enabled.filtered)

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
