import logging
import pickle
import re
from collections.abc import Callable, Generator, Iterator
from contextlib import nullcontext
from datetime import datetime, timedelta
from decimal import Decimal
from tempfile import SpooledTemporaryFile

import pandas as pd
from django.db import models, transaction
from django.db.models import Count, F, Max, OuterRef, Q, Subquery, Sum
from django.db.models.fields.json import KeyTextTransform
from django.db.models.functions import Cast
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame
from polymorphic.models import PolymorphicModel

from quant_tick.constants import MAX_CALLBACK_CANDLE_GAP, FileData
from quant_tick.lib import (
    aggregate_candle,
    filter_by_timestamp,
    get_current_time,
    get_min_time,
    get_next_cache,
    merge_cache,
    parse_datetime,
    to_utc_datetime,
)
from quant_tick.lib.candles import set_variance_prices, variance_prices
from quant_tick.lib.volume_brackets import parse_volume_brackets

from .base import AbstractCodeName, BigDecimalField, JSONField
from .trades import TradeData

logger = logging.getLogger(__name__)


def camel_to_snake(value: str) -> str:
    """Convert camelCase to snake_case."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()


class Candle(AbstractCodeName, PolymorphicModel):
    """Base candle model with optional json_data.volume_brackets quote cutoffs."""

    symbol = models.ForeignKey(
        "quant_tick.Symbol",
        on_delete=models.CASCADE,
        verbose_name=_("symbol"),
    )
    date_from = models.DateField(_("date from"), null=True)
    date_to = models.DateField(_("date to"), null=True)
    json_data = JSONField(_("json data"), default=dict)
    is_active = models.BooleanField(_("active"), default=True)
    rebuild_from = models.DateTimeField(_("rebuild from"), null=True, blank=True)

    def initialize(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
        *,
        max_gap: timedelta = timedelta(0),
        source_ids: dict[int, datetime] | None = None,
    ) -> tuple[datetime, datetime, dict]:
        """Clamp the requested range to available trade and cache data."""
        timestamp_range = self.symbol.clamp_timestamp_range(
            timestamp_from, timestamp_to
        )
        if timestamp_range is None:
            return timestamp_to, timestamp_to, {}
        timestamp_from, timestamp_to = timestamp_range
        # Is there a specific date from?
        if self.date_from:
            min_timestamp_from = parse_datetime(self.date_from)
            ts_from = max(timestamp_from, min_timestamp_from)
        else:
            ts_from = timestamp_from
        # Is there a specific date to?
        if self.date_to:
            max_timestamp_to = parse_datetime(self.date_to)
            ts_to = min(timestamp_to, max_timestamp_to)
        else:
            ts_to = timestamp_to
        # Does it have trade data?
        first_trade = self.get_history_anchor()
        if first_trade and ts_from < first_trade[1]:
            ts_from = first_trade[1]
        last_trade = (
            TradeData.objects.filter(symbol=self.symbol)
            .only("timestamp", "frequency")
            .last()
        )
        if last_trade:
            max_ts_to = min(
                last_trade.timestamp + pd.Timedelta(f"{last_trade.frequency}min"),
                ts_to,
            )
        else:
            max_ts_to = ts_to
        ts_to = min(max_ts_to, ts_to)
        # Does it have a cache?
        candle_cache = self.get_candle_cache(ts_from, ts_to, retry)
        if candle_cache:
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if retry:
                ts_from = self.get_retry_timestamp_from(ts_from, cache_end)
            else:
                # Gap: requested start is after cache end
                if ts_from > cache_end:
                    ts_from = ts_to  # Force no processing
                else:
                    ts_from = cache_end
            data = candle_cache.json_data
            if retry and data.get("next"):
                ts_from = min(ts_from, cache_end)
            data.pop("sources", None)
            data.pop("targets", None)
            if ts_from < ts_to:
                self._restore_variance(data, cache_end, max_gap, source_ids)
        else:
            if retry:
                first_cache = (
                    CandleCache.objects.filter(candle=self)
                    .order_by("timestamp")
                    .values_list("timestamp", flat=True)
                    .first()
                )
                if first_cache is not None:
                    # A compacted checkpoint only describes its terminal state.
                    # Stateful candles cannot restart inside it with empty totals.
                    ts_from = self.get_retry_timestamp_from(
                        ts_from, min(ts_from, first_cache)
                    )
            data = self.get_initial_cache(ts_from)
        return ts_from, ts_to, data

    def get_candle_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
    ):
        """Get candle cache."""
        queryset = CandleCache.objects.filter(candle=self).only(
            "timestamp",
            "frequency",
            "json_data",
        )
        if not retry:
            return (
                queryset.filter(timestamp__lte=timestamp_to)
                .order_by("-timestamp")
                .first()
            )
        for candle_cache in (
            queryset.filter(timestamp__lte=timestamp_from)
            .order_by("-timestamp")
            .iterator()
        ):
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if cache_end <= timestamp_from:
                return candle_cache
        return None

    def get_initial_cache(self, timestamp: datetime) -> dict:
        """Hook for the initial cache state."""
        return {}

    def get_retry_timestamp_from(
        self, timestamp_from: datetime, cache_end: datetime
    ) -> datetime:
        """Return timestamp for retry."""
        return cache_end

    def get_cache_data(self, timestamp: datetime, data: dict) -> dict:
        """Hook for per-slice cache updates."""
        return data

    def get_source_timestamp_from(self, timestamp: datetime, data: dict) -> datetime:
        pending = (data or {}).get("next", {})
        return min(timestamp, parse_datetime(pending.get("timestamp", timestamp)))

    def get_collection_range(self, timestamp_from, timestamp_to, retry):
        return timestamp_from, timestamp_to

    @staticmethod
    def _legacy_history_from(config, first_timestamp):
        """A legacy adaptive cache does not identify the original requested start."""
        if config.get("moving_average_number_of_days"):
            return None
        return first_timestamp

    def get_history_from(self, timestamp_from, retry):
        """Preserve known request bounds; leave legacy adaptive bounds unknown."""
        first = (
            CandleCache.objects.filter(candle=self)
            .order_by("timestamp")
            .values("timestamp", "json_data__history_from")
            .first()
        )
        if first is not None:
            saved = first["json_data__history_from"]
            saved = (
                self._legacy_history_from(
                    self.json_data,
                    first["timestamp"],
                )
                if saved is None
                else parse_datetime(saved)
            )
            if saved is None:
                # A clipped retry cannot establish the original requested start.
                return None
            timestamp_from = min(timestamp_from, saved) if retry else saved
        return max(
            [timestamp_from]
            + [
                parse_datetime(date)
                for date in (self.date_from, self.symbol.date_from)
                if date is not None
            ]
        )

    def get_history_anchor(self):
        if "_history_anchor" in self.__dict__:
            return self._history_anchor
        return (
            TradeData.objects.filter(symbol=self.symbol)
            .order_by("timestamp")
            .values_list("pk", "timestamp")
            .first()
        )

    def get_repair_start(self, timestamp, *, max_gap):
        return timestamp

    def get_incomplete_candle(
        self, timestamp: datetime, data: list, cache_data: dict
    ) -> tuple[list, dict]:
        """Emit a pending candle before a calendar reset, if the type requires it."""
        return data, cache_data

    def candles(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
        assert_lease_owned: Callable[[], None] | None = None,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> None:
        """Resume running totals or rebuild after a persisted trade repair.

        Trade writes mark every series that has processed the affected time.
        A marked series rebuilds through its previous checkpoint before clearing
        the request in the replacement transaction. Automatic repairs finish that
        history before attempting a later append. Failed or interrupted rebuilds
        retain both the request and the saved candle data. Callbacks may skip
        short missing partitions; later inserts mark those periods for rebuilding.
        A stricter command must retain a repair if it cannot rebuild a day that
        the callback can process. Legacy repairs select that same connected
        prefix, while explicit retries also retain their requested earlier bound.
        New checkpoints retain the requested history start, widened when a retry
        consumes earlier trades, separately from candle labels and the first
        available partition. Adaptive warmup precedes it. Legacy adaptive caches
        retain their unknown start across clipped retries.
        Content-preserving trade compaction does not invalidate running totals.
        Reads stay outside the symbol lock; source IDs, warmup eligibility and the
        pending repair marker are rechecked under it before each prepared write.
        """
        parse_volume_brackets(self.json_data.get("volume_brackets"))
        timestamp_from = parse_datetime(timestamp_from)
        timestamp_to = parse_datetime(timestamp_to)
        requested_from = timestamp_from
        with TradeData.storage_transaction(self.symbol, assert_lease_owned):
            state = Candle.objects.non_polymorphic().select_for_update().get(pk=self.pk)
            self.rebuild_from = state.rebuild_from
            history_from = self.get_history_from(timestamp_from, retry)
            revision = self._cache_revision()
            watermark = (
                TradeData.objects.order_by("-pk").values_list("pk", flat=True).first()
                or 0
            )
            repair_until = None
            repair_only = False
            resume_to = None
            if self.rebuild_from is not None and (
                retry or self.rebuild_from < timestamp_to
            ):
                coverage = (
                    CandleCache.objects.filter(candle=self)
                    .annotate(
                        covered_until=F("timestamp")
                        + models.ExpressionWrapper(
                            Cast("frequency", models.IntegerField())
                            * timedelta(minutes=1),
                            output_field=models.DurationField(),
                        )
                    )
                    .aggregate(last=Max("covered_until"))
                )
                start = self.rebuild_from
                if history_from is not None:
                    start = max(start, history_from)
                timestamp_from = min(timestamp_from, start) if retry else start
                # A repaired threshold can move every later candle boundary.
                repair_until = coverage["last"] or timestamp_to
                repair_only = not retry
                if repair_only:
                    resume_to = timestamp_to if timestamp_to > repair_until else None
                    timestamp_to = repair_until
                else:
                    timestamp_to = max(timestamp_to, repair_until)
                retry = True
        with (
            SpooledTemporaryFile(max_size=1024 * 1024)
            if retry
            else nullcontext() as prepared
        ):
            try:
                self._collect_candles(
                    timestamp_from,
                    timestamp_to,
                    retry,
                    assert_lease_owned,
                    max_gap=max_gap,
                    prepared=prepared,
                    revision=revision,
                    watermark=watermark,
                    repair_until=repair_until,
                    repair_only=repair_only,
                    history_from=history_from,
                    requested_from=requested_from,
                )
            finally:
                self.__dict__.pop("_source_ids", None)
                self.__dict__.pop("_warmup_history", None)
                self.__dict__.pop("_moving_average_values", None)
                self.__dict__.pop("_history_anchor", None)
                self.__dict__.pop("_window_anchor", None)
        if resume_to is not None and self.rebuild_from is None:
            self.candles(
                repair_until,
                resume_to,
                assert_lease_owned=assert_lease_owned,
                max_gap=max_gap,
            )

    @classmethod
    def invalidate_from(cls, symbol, timestamp, timestamp_to):
        """Persist repairs before the trade write, under its symbol lock.

        New append-only data has no preceding checkpoint to invalidate. Every
        historical insert/replacement is conservatively treated as changed,
        regardless of the old partition's existence or validation status.
        Ignore partitions before the requested/configured start and, for adaptive
        candles, the finite warmup needed at that start. An older insert can also
        establish the callback's history anchor for a skipped day, but only if its
        warmup has usable coverage and a positive threshold. Legacy adaptive
        bounds follow the connected prefix;
        unrelated disconnected corrections must not replay the saved series.
        """
        latest = (
            CandleCache.objects.filter(candle_id=OuterRef("pk"))
            .order_by("-timestamp")
            .annotate(
                covered_until=F("timestamp")
                + models.ExpressionWrapper(
                    Cast("frequency", models.IntegerField()) * timedelta(minutes=1),
                    output_field=models.DurationField(),
                )
            )
            .values("covered_until")[:1]
        )
        first = CandleCache.objects.filter(candle_id=OuterRef("pk")).order_by(
            "timestamp"
        )
        candidates = (
            cls.objects.non_polymorphic()
            .alias(processed_until=Subquery(latest))
            .filter(symbol=symbol, processed_until__gt=timestamp)
            .filter(Q(rebuild_from__isnull=True) | Q(rebuild_from__gt=timestamp))
            .annotate(
                history_from=Subquery(first.values("json_data__history_from")[:1]),
                first_timestamp=Subquery(first.values("timestamp")[:1]),
            )
            .values_list(
                "pk", "date_from", "json_data", "history_from", "first_timestamp"
            )
        )
        ids = []
        first_trade = None
        history_read = False
        prefixes = {}
        activity = {}

        def connected_start(lower, upper):
            key = lower, upper
            if key not in prefixes:
                prefixes[key] = TradeData.objects.connected_start(
                    symbol, lower, upper, max_gap=MAX_CALLBACK_CANDLE_GAP
                )
            return prefixes[key]

        def enables_warmup(start, first_timestamp, days, sample_type):
            nonlocal first_trade, history_read
            if not history_read:
                first_trade = (
                    TradeData.objects.filter(symbol=symbol)
                    .order_by("timestamp")
                    .values_list("timestamp", flat=True)
                    .first()
                )
                history_read = True
            if first_trade is None or first_trade <= start:
                return False
            # Only the warmup starting on the first stored trade's day can gain
            # a tolerated leading gap from an older history anchor. It need not
            # be the first requested day's warmup.
            lower = get_min_time(first_trade, "1d")
            upper = lower + timedelta(days=days)
            if (
                first_trade == lower
                or first_trade - lower > MAX_CALLBACK_CANDLE_GAP
                or upper >= first_timestamp
                or connected_start(lower, upper) - lower > MAX_CALLBACK_CANDLE_GAP
            ):
                return False
            key = lower, upper, sample_type
            if key not in activity:
                totals = TradeData.objects.filter(
                    symbol=symbol, timestamp__gte=lower, timestamp__lt=upper
                ).aggregate(
                    total=Sum(
                        Cast(
                            KeyTextTransform.from_lookup(
                                f"json_data__candle__{sample_type}"
                            ),
                            BigDecimalField("total"),
                        )
                    ),
                    unverified=Count("pk", filter=Q(ok=False) | Q(ok__isnull=True)),
                )
                activity[key] = (
                    Decimal(0)
                    if totals["unverified"]
                    else totals["total"] or Decimal(0)
                )
            return activity[key] > 0

        for pk, date_from, config, history_from, first_timestamp in candidates:
            days = config.get("moving_average_number_of_days", 0)
            legacy_adaptive = days and history_from is None
            if history_from is None:
                history_from = cls._legacy_history_from(config, first_timestamp)
            bounds = [
                parse_datetime(value)
                for value in (date_from, symbol.date_from, history_from)
                if value is not None
            ]
            start = max(bounds) if bounds else None
            if days and start is not None:
                start = get_min_time(start, "1d") - timedelta(days=days)
            if start is not None and timestamp_to <= start:
                if days and enables_warmup(
                    start, first_timestamp, days, config["sample_type"]
                ):
                    ids.append(pk)
                continue
            if legacy_adaptive and timestamp_to < first_timestamp:
                connected = connected_start(timestamp_to, first_timestamp)
                if connected > timestamp_to + MAX_CALLBACK_CANDLE_GAP:
                    prefix = get_min_time(connected, "1d")
                    start = max(start, prefix) if start is not None else prefix
            if (
                start is not None
                and timestamp_to <= start
                and (
                    not days
                    or not enables_warmup(
                        start, first_timestamp, days, config["sample_type"]
                    )
                )
            ):
                continue
            ids.append(pk)
        cls.objects.non_polymorphic().filter(pk__in=ids).update(rebuild_from=timestamp)

    def _cache_revision(self):
        return (
            CandleCache.objects.filter(candle=self)
            .order_by("-pk")
            .values_list("pk", flat=True)
            .first()
        )

    def _lock_write(self, revision, source_ids, source_from, source_to, watermark):
        """Check caches and immutable source rows with the symbol lock held."""
        state = (
            Candle.objects.non_polymorphic()
            .select_for_update()
            .only("rebuild_from")
            .get(pk=self.pk)
        )
        if state.rebuild_from != self.rebuild_from:
            raise RuntimeError(
                "Trade source changed during aggregation; retry collection"
            )
        if self._cache_revision() != revision:
            raise RuntimeError(
                "Candle state changed during aggregation; retry collection"
            )
        if self._source_changed(source_ids, source_from, source_to, watermark):
            raise RuntimeError(
                "Trade source changed during aggregation; retry collection"
            )

    def _source_changed(self, source_ids, source_from, source_to, watermark):
        missing = [
            start for start, available in self._warmup_history.items() if not available
        ]
        if (
            missing
            and TradeData.objects.filter(
                symbol=self.symbol, pk__gt=watermark, timestamp__lte=max(missing)
            ).exists()
        ):
            return True
        ids = list(source_ids)
        for start in range(0, len(ids), 1000):
            chunk = ids[start : start + 1000]
            if TradeData.objects.filter(pk__in=chunk).count() != len(chunk):
                return True
        return (
            TradeData.objects.overlapping(
                self.symbol, source_from, source_to, (1, 60, 1440)
            )
            .filter(pk__gt=watermark)
            .exists()
        )

    def _restore_variance(self, data, cache_end, max_gap, source_ids):
        """Fill missing positive-price endpoints in older running totals once.

        Normal checkpoints need no reads. Older mixed-sign OHLC cannot describe
        these endpoints; use only the pending candle's consumed tail. Trade
        repairs rewind before this state, so this is not change detection.
        """
        pending = data.get("next", {})
        if "open" not in pending:
            return
        try:
            variance_prices(pending)
            return
        except ValueError:
            pass
        start = get_min_time(pending["timestamp"], "1min")
        frames = []
        processed = start
        for lower, upper, row in self.iter_all(start, cache_end, max_gap=max_gap):
            frame = self.get_data_frame(lower, upper, row)
            if not frame.empty:
                frames.append(frame)
            if source_ids is not None:
                source_ids[row.pk] = row.timestamp + timedelta(minutes=row.frequency)
            processed = upper
        if processed < cache_end or not frames:
            raise ValueError(
                "Pending candle trades are unavailable; retry from before its checkpoint"
            )
        frame = pd.concat(frames, ignore_index=True)
        counts = (
            frame.get("totalTicks", frame.get("ticks", pd.Series(1, index=frame.index)))
            .fillna(1)
            .iloc[::-1]
            .cumsum()
        )
        count = int(counts.searchsorted(pending["ticks"])) + 1
        if count > len(frame) or counts.iloc[count - 1] != pending["ticks"]:
            raise ValueError(
                "Pending candle trades are incomplete; retry from before its checkpoint"
            )
        rebuilt = self._aggregate_candle(frame.iloc[-count:])
        set_variance_prices(pending, *variance_prices(rebuilt))

    def _collect_candles(
        self,
        timestamp_from,
        timestamp_to,
        retry,
        assert_lease_owned,
        *,
        max_gap,
        prepared,
        revision,
        watermark,
        repair_until,
        repair_only,
        history_from,
        requested_from,
    ):
        timestamp_from, timestamp_to = self.get_collection_range(
            timestamp_from, timestamp_to, retry
        )
        if repair_only:
            timestamp_to = repair_until
        if retry and history_from is not None:
            history_from = min(history_from, timestamp_from)
        source_ids = self._source_ids = {}
        self._warmup_history = {}
        self._moving_average_values = {}
        self._history_anchor = self.get_history_anchor()
        # Include warmup examined while selecting a repair start, even if that
        # day is skipped. A concurrent backfill can make it eligible.
        source_from = self.get_source_timestamp_from(timestamp_from, {})
        if repair_until is not None and history_from is None:
            start = self.get_repair_start(
                timestamp_from, max_gap=max(max_gap, MAX_CALLBACK_CANDLE_GAP)
            )
            timestamp_from = start if repair_only else min(requested_from, start)
        min_ts_from, max_ts_to, cache_data = self.initialize(
            timestamp_from,
            timestamp_to,
            retry,
            max_gap=max_gap,
            source_ids=source_ids,
        )
        if min_ts_from >= max_ts_to:
            return
        if history_from is not None:
            history_from = max(
                [min(history_from, min_ts_from)]
                + [
                    parse_datetime(value)
                    for value in (self.date_from, self.symbol.date_from)
                    if value is not None
                ]
            )
        source_from = min(
            source_from,
            self.get_source_timestamp_from(min_ts_from, cache_data),
        )
        if retry:
            timestamp_delete_from = self.get_retry_timestamp_delete_from(
                min_ts_from, cache_data
            )
        processed_until = min_ts_from
        prepared_count = 0

        def save_partition(ts_from, ts_to, data):
            nonlocal prepared_count, revision, source_from
            if history_from is not None:
                cache_data["history_from"] = history_from
            if prepared is not None:
                pickle.dump((ts_from, ts_to, cache_data, data), prepared)
                prepared_count += 1
            else:
                with TradeData.storage_transaction(self.symbol, assert_lease_owned):
                    self._lock_write(
                        revision, source_ids, source_from, ts_to, watermark
                    )
                    self.write_cache(ts_from, ts_to, cache_data)
                    self.write_data(ts_from, ts_to, data)
                    revision = self._cache_revision()
                    source_from = ts_to
                    source_ids.clear()
                    self._warmup_history.clear()

        def skipped(ts_from, ts_to, trade_data, quiet):
            nonlocal processed_until
            source_ids[trade_data.pk] = trade_data.timestamp + timedelta(
                minutes=trade_data.frequency
            )
            if quiet:
                # Quiet days still need a checkpoint: a later warmup repair can
                # make them eligible even when no published candles remain.
                save_partition(ts_from, ts_to, [])
            processed_until = ts_to

        for ts_from, ts_to, trade_data in self.iter_all(
            min_ts_from,
            max_ts_to,
            max_gap=max_gap,
            require_all=retry,
            on_skipped=skipped,
        ):
            source_ids[trade_data.pk] = trade_data.timestamp + timedelta(
                minutes=trade_data.frequency
            )
            trade_candle = self.get_trade_candle(ts_from, ts_to, trade_data)
            df = (
                pd.DataFrame([])
                if trade_candle is not None
                else self.get_data_frame(ts_from, ts_to, trade_data)
            )
            boundary_data, cache_data = self.get_incomplete_candle(
                ts_from, [], cache_data
            )
            cache_data = self.get_cache_data(ts_from, cache_data)
            data, cache_data = self.aggregate(
                ts_from,
                ts_to,
                df,
                cache_data,
                trade_candle=trade_candle,
            )
            save_partition(ts_from, ts_to, boundary_data + data)
            ts = ts_to.replace(tzinfo=None)
            logger.info(f"Candle {self}: {ts}")
            processed_until = ts_to
        if retry and processed_until < max_ts_to:
            raise ValueError(
                "Candle retry stopped before all requested trade partitions were read"
            )
        if repair_until is not None and processed_until < repair_until:
            raise ValueError(
                "Candle repair cannot rebuild through the saved checkpoint"
            )
        if prepared is not None:
            prepared.seek(0)
            with TradeData.storage_transaction(self.symbol, assert_lease_owned):
                self._lock_write(
                    revision, source_ids, source_from, timestamp_to, watermark
                )
                self.on_retry(
                    min_ts_from, max_ts_to, timestamp_delete_from=timestamp_delete_from
                )
                for _ in range(prepared_count):
                    ts_from, ts_to, cache_data, data = pickle.load(prepared)
                    self.write_cache(ts_from, ts_to, cache_data)
                    self.write_data(ts_from, ts_to, data)
                if repair_until is not None:
                    Candle.objects.non_polymorphic().filter(pk=self.pk).update(
                        rebuild_from=None
                    )
                    self.rebuild_from = None

    def get_retry_timestamp_delete_from(
        self, timestamp_from: datetime, cache_data: dict | None
    ) -> datetime:
        """Return the first persisted candle timestamp made unsafe by retry."""
        next_data = (cache_data or {}).get("next")
        if not isinstance(next_data, dict):
            return timestamp_from

        next_timestamp = next_data.get("timestamp")
        if isinstance(next_timestamp, str):
            next_timestamp = parse_datetime(next_timestamp)
        elif isinstance(next_timestamp, pd.Timestamp):
            next_timestamp = next_timestamp.to_pydatetime()

        if isinstance(next_timestamp, datetime):
            return min(timestamp_from, next_timestamp)
        return timestamp_from

    def on_retry(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        timestamp_delete_from: datetime | None = None,
    ) -> None:
        """Delete prior rows inside the prepared retry's replacement transaction."""
        timestamp_delete_from = timestamp_delete_from or timestamp_from
        with transaction.atomic():
            self.delete_overlapping_cache(timestamp_from, timestamp_to)
            CandleData.objects.filter(
                candle=self, timestamp__gte=timestamp_delete_from
            ).delete()

    def get_overlapping_cache_ids(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
    ) -> list[int]:
        """Return cache ids overlapping the retry window."""
        cache_ids = []
        for candle_cache in (
            CandleCache.objects.filter(candle=self, timestamp__lt=timestamp_to)
            .only("id", "timestamp", "frequency")
            .iterator()
        ):
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if cache_end > timestamp_from:
                cache_ids.append(candle_cache.id)
        return cache_ids

    def get_cache_ids_from_boundary(self, timestamp_from: datetime) -> list[int]:
        """Return cache ids whose cached interval extends past timestamp_from."""
        cache_ids = []
        for candle_cache in (
            CandleCache.objects.filter(candle=self)
            .only("id", "timestamp", "frequency")
            .iterator()
        ):
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if cache_end > timestamp_from:
                cache_ids.append(candle_cache.id)
        return cache_ids

    def delete_cache_from_boundary(self, timestamp_from: datetime) -> int:
        """Delete cache whose cached interval extends past timestamp_from."""
        cache_ids = self.get_cache_ids_from_boundary(timestamp_from)
        if not cache_ids:
            return 0
        deleted, _ = CandleCache.objects.filter(id__in=cache_ids).delete()
        return deleted

    def delete_overlapping_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        cache_ids: list[int] | None = None,
    ) -> int:
        """Delete cache overlapping the retry window."""
        cache_ids = (
            self.get_overlapping_cache_ids(timestamp_from, timestamp_to)
            if cache_ids is None
            else cache_ids
        )
        if not cache_ids:
            return 0
        deleted, _ = CandleCache.objects.filter(id__in=cache_ids).delete()
        return deleted

    def iter_all(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
        require_all: bool = False,
        on_skipped: Callable | None = None,
    ) -> Generator[tuple[datetime, datetime, TradeData], None, None]:
        """Yield eligible slices until a gap exceeds max_gap.

        Repairs require verified source partitions before replacing saved output.
        A retry also preserves output when affected warmup is unavailable.
        An unrelated skipped day or a verified quiet callback warmup may produce
        no candles; report that inspected slice to the caller's completion check.
        """
        max_ts_to = get_min_time(get_current_time(), value="1min")
        ts_to = min(timestamp_to, max_ts_to)
        if timestamp_from < ts_to:
            queryset = (
                TradeData.objects.overlapping(
                    self.symbol,
                    timestamp_from,
                    ts_to,
                    (1, 60, 1440),
                )
                .order_by("timestamp")
                .only("timestamp", "frequency", "ok", *list(FileData))
            )
            expected_from = timestamp_from
            for obj in queryset.iterator(chunk_size=100):
                obj_from = obj.timestamp
                obj_to = obj.timestamp + pd.Timedelta(f"{obj.frequency}min")
                if obj_to <= expected_from:
                    continue
                if obj_from > expected_from:
                    if max_gap <= timedelta(0):
                        logger.warning(
                            "Candle %s stopped on TradeData gap: expected next timestamp %s but found %s",
                            self,
                            expected_from,
                            obj_from,
                        )
                        break
                    gap = obj_from - expected_from
                    missing_minutes = gap.total_seconds() / 60
                    oversized = gap > max_gap
                    action = "stopped on oversized" if oversized else "skipping"
                    logger.error(
                        "Candle %s (%s %s) %s TradeData gap: %s to %s (%s missing minutes; limit %s)",
                        self,
                        self.symbol.exchange,
                        self.symbol.api_symbol,
                        action,
                        expected_from,
                        obj_from,
                        missing_minutes,
                        max_gap,
                    )
                    if oversized:
                        break
                # Clamp to requested range
                td_from = max(obj_from, expected_from)
                td_to = min(obj_to, ts_to, max_ts_to)
                if td_from < td_to:
                    if (
                        require_all
                        and self.rebuild_from is not None
                        and obj.ok is not True
                    ):
                        raise ValueError(
                            "Candle repair cannot aggregate an unverified trade partition"
                        )
                    if self.can_aggregate(td_from, td_to, max_gap=max_gap):
                        yield td_from, td_to, obj
                    else:
                        quiet = self.can_skip_aggregation(td_from, max_gap=max_gap)
                        if (
                            require_all
                            and not quiet
                            and (
                                CandleData.objects.filter(
                                    candle=self,
                                    timestamp__gte=td_from,
                                    timestamp__lt=td_to,
                                ).exists()
                                or self.get_overlapping_cache_ids(td_from, td_to)
                                or (
                                    self.rebuild_from is not None
                                    and td_to > self.rebuild_from
                                    and max_gap < MAX_CALLBACK_CANDLE_GAP
                                    and self.can_aggregate(
                                        td_from, td_to, max_gap=MAX_CALLBACK_CANDLE_GAP
                                    )
                                )
                            )
                        ):
                            raise ValueError(
                                "Candle retry cannot aggregate a partition with unavailable warmup"
                            )
                        if on_skipped is not None:
                            on_skipped(td_from, td_to, obj, quiet)
                expected_from = obj_to

    def get_data_frame(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        trade_data: TradeData,
    ) -> DataFrame:
        """Load and clip one TradeData slice."""
        df = trade_data.get_data_frame(self.json_data["source_data"])
        if df is not None and len(df):
            return filter_by_timestamp(df, timestamp_from, timestamp_to).reset_index(
                drop=True
            )
        return pd.DataFrame([])

    def get_trade_candle(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        trade_data: TradeData,
    ) -> dict | None:
        """Return a trade candle when this slice can use one."""
        return None

    def can_aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> bool:
        """Whether this trade-data slice should be processed."""
        return True

    def can_skip_aggregation(self, timestamp, *, max_gap):
        """Whether complete inputs deliberately produce no candles."""
        return False

    def aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data_frame: DataFrame,
        cache_data: dict | None = None,
        trade_candle: dict | None = None,
    ) -> tuple[list, dict | None]:
        """Aggregate trade data into completed candles and cache state."""
        raise NotImplementedError

    def _preprocess_data(self, data_frame: DataFrame, cache_data: dict) -> DataFrame:
        """Preprocess data before iteration. Override in mixins."""
        return data_frame

    def _aggregate_candle(
        self, df: DataFrame, timestamp: datetime | None = None
    ) -> dict:
        """Aggregate one candle payload from a trade slice."""
        return aggregate_candle(
            df,
            timestamp=timestamp,
            min_volume_exponent=self.json_data.get("min_volume_exponent"),
            min_notional_exponent=self.json_data.get("min_notional_exponent"),
            volume_brackets=self.json_data.get("volume_brackets"),
        )

    def _merge_cache(self, prev: dict, curr: dict) -> dict:
        """Hook for merging cached candle state into a finished candle."""
        return merge_cache(prev, curr)

    def _get_next_cache(
        self,
        df: DataFrame,
        cache_data: dict,
        timestamp: datetime | None = None,
    ) -> dict:
        """Hook for building the next incomplete-cache payload."""
        return get_next_cache(
            df,
            cache_data,
            timestamp=timestamp,
            min_volume_exponent=self.json_data.get("min_volume_exponent"),
            min_notional_exponent=self.json_data.get("min_notional_exponent"),
            volume_brackets=self.json_data.get("volume_brackets"),
        )

    def write_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data: dict | None = None,
        data_frame: DataFrame | None = None,
    ) -> None:
        """Replace cache rows in the requested window."""
        data = dict(data or {})
        data.pop("sources", None)
        data.pop("targets", None)
        with transaction.atomic():
            queryset = CandleCache.objects.filter(
                candle=self, timestamp__gte=timestamp_from, timestamp__lt=timestamp_to
            )
            queryset.delete()
            span_minutes = int((timestamp_to - timestamp_from).total_seconds() / 60)
            CandleCache.objects.create(
                candle=self,
                timestamp=timestamp_from,
                frequency=span_minutes,
                json_data=data,
            )

    def write_data(
        self, timestamp_from: datetime, timestamp_to: datetime, json_data: list[dict]
    ) -> None:
        """Append stateful candle rows produced from the current slice."""
        data = []
        for j in json_data:
            data.append(CandleData.objects.from_data(self, j))
        CandleData.objects.bulk_create(data)

    def get_candle_data(
        self,
        timestamp_from: datetime | None = None,
        timestamp_to: datetime | None = None,
        is_complete: bool = True,
    ) -> Iterator[dict]:
        """Yield stored candle rows as plain dicts."""
        queryset = CandleData.objects.filter(candle=self)
        if timestamp_from is not None:
            queryset = queryset.filter(timestamp__gte=timestamp_from)
        if timestamp_to is not None:
            queryset = queryset.filter(timestamp__lt=timestamp_to)
        queryset = queryset.order_by("timestamp", "id")

        for obj in queryset.iterator(chunk_size=10000):
            payload = {}
            for field_name in CandleData.DATA_FIELDS:
                value = getattr(obj, field_name)
                if field_name == "incomplete":
                    if value:
                        payload[field_name] = True
                    continue
                if value is not None:
                    payload[field_name] = value
            if obj.extra_data:
                payload.update(obj.extra_data)
            yield {
                "timestamp": obj.timestamp,
                **payload,
            }

    def process_data_frame(self, df: DataFrame) -> DataFrame:
        """Convert Decimal-valued columns to floats."""
        if df.empty:
            return df
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(
                    lambda x: float(x) if isinstance(x, Decimal) else x
                )
        return df

    class Meta:
        db_table = "quant_tick_candle"
        verbose_name = _("candle")
        verbose_name_plural = _("candles")


class CandleCache(models.Model):
    """Cached incomplete candle state keyed by covered minutes."""

    candle = models.ForeignKey(
        "quant_tick.Candle", related_name="data", on_delete=models.CASCADE
    )
    timestamp = models.DateTimeField(_("timestamp"), db_index=True)
    frequency = models.PositiveIntegerField(_("frequency"), db_index=True)
    json_data = JSONField(_("json data"), default=dict)

    class Meta:
        db_table = "quant_tick_candle_cache"
        ordering = ("timestamp",)
        indexes = (
            models.Index(
                fields=["candle", "timestamp"], name="candle_cache_series_time"
            ),
        )
        verbose_name = verbose_name_plural = _("candle cache")


class CandleDataManager(models.Manager):
    """Manager for constructing candle rows from aggregated data."""

    def from_data(self, candle: Candle, data: dict) -> "CandleData":
        """Build one CandleData row from aggregated candle output."""
        remaining = dict(data)
        kwargs = {
            "candle": candle,
            "timestamp": to_utc_datetime(remaining.pop("timestamp")),
            "extra_data": {},
        }
        for key in list(remaining):
            field_name = camel_to_snake(key)
            if field_name in self.model.DATA_FIELDS:
                kwargs[field_name] = remaining.pop(key)
        if remaining:
            kwargs["extra_data"] = remaining
        return self.model(**kwargs)


class CandleData(models.Model):
    """Stored aggregated candle row."""

    DATA_FIELDS = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "buy_volume",
        "notional",
        "buy_notional",
        "ticks",
        "buy_ticks",
        "realized_variance",
        "incomplete",
    )

    candle = models.ForeignKey(
        "quant_tick.Candle", on_delete=models.CASCADE, verbose_name=_("candle")
    )
    timestamp = models.DateTimeField(_("timestamp"), db_index=True)
    open = BigDecimalField(_("open"), null=True, blank=True)
    high = BigDecimalField(_("high"), null=True, blank=True)
    low = BigDecimalField(_("low"), null=True, blank=True)
    close = BigDecimalField(_("close"), null=True, blank=True)
    volume = BigDecimalField(_("volume"))
    buy_volume = BigDecimalField(_("buy volume"))
    notional = BigDecimalField(_("notional"))
    buy_notional = BigDecimalField(_("buy notional"))
    ticks = models.PositiveIntegerField(_("ticks"))
    buy_ticks = models.PositiveIntegerField(_("buy ticks"))
    realized_variance = BigDecimalField(
        _("realized variance"),
    )
    incomplete = models.BooleanField(_("incomplete"), default=False)
    extra_data = JSONField(_("extra data"), default=dict)
    objects = CandleDataManager()

    class Meta:
        db_table = "quant_tick_candle_data"
        ordering = ("timestamp", "id")
        verbose_name = verbose_name_plural = _("candle data")
