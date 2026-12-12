import logging
import re
from collections.abc import Callable, Generator, Iterator
from datetime import datetime, timedelta
from decimal import Decimal
from functools import cached_property, partial

import pandas as pd
from django.db import models, transaction
from django.db.models import F, OuterRef, Subquery, Sum
from django.db.models.fields.json import KeyTextTransform
from django.db.models.functions import Cast
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame
from polymorphic.models import PolymorphicModel

from quant_tick.constants import MAX_CALLBACK_CANDLE_GAP, FileData, PartitionAction
from quant_tick.controllers.candles import CandleAggregator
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

from .base import AbstractCodeName, BigDecimalField, JSONField
from .trades import TradeData

logger = logging.getLogger(__name__)


def camel_to_snake(value: str) -> str:
    """Convert camelCase to snake_case."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()


def adaptive_warmup_bounds(reference, config):
    """The configured days preceding the reference's UTC day, end exclusive."""
    end = get_min_time(reference, "1d")
    return end - timedelta(days=config["moving_average_number_of_days"]), end


class _AdaptiveRepairHistory:
    """Reuse trade-history reads across the adaptive series affected by one write."""

    def __init__(self, symbol):
        self.symbol = symbol
        self._prefixes = {}
        self._activity = {}

    @cached_property
    def first_trade(self):
        return (
            TradeData.objects.filter(symbol=self.symbol)
            .order_by("timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )

    def connected_start(self, lower, upper):
        key = lower, upper
        if key not in self._prefixes:
            self._prefixes[key] = TradeData.objects.connected_start(
                self.symbol, lower, upper, max_gap=MAX_CALLBACK_CANDLE_GAP
            )
        return self._prefixes[key]

    def enables_skipped_day(self, start, first_checkpoint, days, sample_type):
        first_trade = self.first_trade
        if first_trade is None or first_trade <= start:
            return False
        # Earlier history can make the leading gap on the first trade's day tolerable.
        lower = get_min_time(first_trade, "1d")
        upper = lower + timedelta(days=days)
        if (
            first_trade == lower
            or first_trade - lower > MAX_CALLBACK_CANDLE_GAP
            or upper >= first_checkpoint
            or self.connected_start(lower, upper) - lower > MAX_CALLBACK_CANDLE_GAP
        ):
            return False
        key = lower, upper, sample_type
        if key not in self._activity:
            totals = TradeData.objects.filter(
                symbol=self.symbol, timestamp__gte=lower, timestamp__lt=upper
            ).aggregate(
                total=Sum(
                    Cast(
                        KeyTextTransform.from_lookup(
                            f"json_data__candle__{sample_type}"
                        ),
                        BigDecimalField("total"),
                    )
                )
            )
            self._activity[key] = totals["total"] or Decimal(0)
        return self._activity[key] > 0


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

    def clamp_timestamp_range(self, start, end):
        bounds = self.symbol.clamp_timestamp_range(start, end)
        if bounds is None:
            return None
        start, end = bounds
        if self.date_from:
            start = max(start, parse_datetime(self.date_from))
        if self.date_to:
            end = min(end, parse_datetime(self.date_to))
        return start, end

    def initialize(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
        *,
        max_gap: timedelta = timedelta(0),
        run: CandleAggregator | None = None,
    ) -> tuple[datetime, datetime, dict]:
        """Resume from a checkpoint within the available trade history."""
        bounds = self.clamp_timestamp_range(timestamp_from, timestamp_to)
        if bounds is None:
            return timestamp_to, timestamp_to, {}
        start, end = bounds
        first = run.history_anchor if run else self.get_history_anchor()
        if first:
            start = max(start, first[1])
        last = (
            TradeData.objects.filter(symbol=self.symbol)
            .only("timestamp", "frequency")
            .last()
        )
        if last:
            end = min(end, last.timestamp + timedelta(minutes=last.frequency))

        cache = (
            self.get_retry_cache(start, end)
            if retry
            else self.get_candle_cache(start, end)
        )
        if cache is None:
            if retry:
                start = self._uncached_retry_start(start, max_gap)
            anchor = run.window_anchor if run else None
            return start, end, self.get_initial_cache(start, anchor=anchor)

        if run is not None and cache.frequency == 0:
            run.restart = cache
        cache_end = cache.timestamp + timedelta(minutes=cache.frequency)
        data = cache.json_data
        if not retry:
            return cache_end, end, data

        # A zero-length restart already fixes the invalidated boundary.
        if cache.frequency:
            cache_end, data = self.get_rollback_state(start, cache_end, data)
        start = self.get_retry_timestamp_from(start, cache_end, max_gap=max_gap)
        if data.get("next") or cache.frequency == 0:
            start = min(start, cache_end)
        return start, end, data

    def _uncached_retry_start(self, start, max_gap):
        first = (
            CandleCache.objects.filter(candle=self)
            .order_by("timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )
        if first is None:
            return start
        # A compacted checkpoint only describes its terminal state.
        return self.get_retry_timestamp_from(
            start, min(start, first), max_gap=max_gap, cached=False
        )

    def get_candle_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
    ):
        """Resume unfinished rollback state before later independent checkpoints."""
        queryset = self.get_cache_queryset().only(
            "timestamp",
            "frequency",
            "json_data",
        )
        restart = (
            queryset.filter(
                frequency=0,
                timestamp__lte=timestamp_from if retry else timestamp_to,
            )
            .order_by("timestamp")
            .first()
        )
        if restart is not None:
            return restart
        if not retry:
            return (
                queryset.filter(timestamp__lte=timestamp_to)
                .order_by("-timestamp")
                .first()
            )
        return (
            queryset.filter(
                timestamp__lte=timestamp_from, covered_until__lte=timestamp_from
            )
            .order_by("-timestamp")
            .first()
        )

    def get_cache_queryset(self):
        return CandleCache.objects.filter(candle=self).alias(
            covered_until=CandleCache.end_expression()
        )

    def get_retry_cache(self, timestamp_from, timestamp_to):
        """Select state that can resume before replacing dependent candle rows."""
        return self.get_candle_cache(timestamp_from, timestamp_to, retry=True)

    def get_initial_cache(self, timestamp: datetime, *, anchor=None) -> dict:
        """Hook for the initial cache state."""
        return {}

    def get_retry_timestamp_from(
        self,
        timestamp_from: datetime,
        cache_end: datetime,
        *,
        max_gap: timedelta = timedelta(0),
        cached: bool = True,
    ) -> datetime:
        """Return timestamp for retry."""
        return cache_end

    def get_cache_data(self, timestamp: datetime, data: dict, *, run=None) -> dict:
        """Hook for per-slice cache updates."""
        return data

    def get_rollback_state(self, timestamp, restart, data):
        """Keep running state unless a configured reset already ended its period."""
        return restart, data

    def get_repair_state(self, timestamp, restart, data):
        return self.get_rollback_state(timestamp, restart, data)

    def get_source_timestamp_from(self, timestamp: datetime, data: dict) -> datetime:
        pending = (data or {}).get("next", {})
        return min(timestamp, parse_datetime(pending.get("timestamp", timestamp)))

    def get_collection_range(self, timestamp_from, timestamp_to, retry, *, run=None):
        return timestamp_from, timestamp_to

    @staticmethod
    def _checkpoint_history_from(saved, first_timestamp, config):
        if saved is not None:
            return parse_datetime(saved)
        if config.get("moving_average_number_of_days"):
            raise ValueError(
                "Adaptive candle checkpoint is missing history_from. "
                "Backfill its original requested start before collection."
            )
        return first_timestamp

    def get_history_from(self, timestamp_from, retry):
        """Keep the original requested start, extending it on an earlier retry."""
        first = (
            CandleCache.objects.filter(candle=self)
            .order_by("timestamp")
            .values("timestamp", "json_data__history_from")
            .first()
        )
        if first is not None:
            saved = self._checkpoint_history_from(
                first["json_data__history_from"], first["timestamp"], self.json_data
            )
            timestamp_from = min(timestamp_from, saved) if retry else saved
        return self.clamp_history_from(timestamp_from)

    def clamp_history_from(self, timestamp_from):
        return max(
            [timestamp_from]
            + [
                parse_datetime(date)
                for date in (self.date_from, self.symbol.date_from)
                if date is not None
            ]
        )

    def get_history_anchor(self):
        return (
            TradeData.objects.filter(symbol=self.symbol)
            .order_by("timestamp")
            .values_list("pk", "timestamp")
            .first()
        )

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
        """Aggregate stored trades from the last usable checkpoint."""
        CandleAggregator(self).run(
            timestamp_from,
            timestamp_to,
            retry=retry,
            assert_lease_owned=assert_lease_owned,
            max_gap=max_gap,
        )

    @classmethod
    def invalidate_from(cls, symbol, timestamp, timestamp_to):
        """Roll back series affected by a historical trade write under the symbol lock."""
        candidates = cls._series_processed_after(symbol, timestamp)
        history = _AdaptiveRepairHistory(symbol)
        affected_ids = [
            series.pk
            for series in candidates
            if cls._needs_trade_rollback(series, timestamp_to, history)
        ]
        for candle in cls.objects.filter(pk__in=affected_ids).select_related("symbol"):
            candle.rollback_cache(timestamp, timestamp_to)

    @classmethod
    def _series_processed_after(cls, symbol, changed_from):
        """An append at or beyond the latest checkpoint cannot invalidate earlier output."""
        latest = (
            CandleCache.objects.filter(candle_id=OuterRef("pk"))
            .order_by("-timestamp")
            .annotate(covered_until=CandleCache.end_expression())
            .values("covered_until")[:1]
        )
        first = CandleCache.objects.filter(candle_id=OuterRef("pk")).order_by(
            "timestamp"
        )
        return (
            cls.objects.non_polymorphic()
            .alias(processed_until=Subquery(latest))
            .filter(symbol=symbol, processed_until__gt=changed_from)
            .annotate(
                history_from=Subquery(first.values("json_data__history_from")[:1]),
                first_timestamp=Subquery(first.values("timestamp")[:1]),
            )
            .values_list(
                "pk",
                "date_from",
                "json_data",
                "history_from",
                "first_timestamp",
                named=True,
            )
        )

    @classmethod
    def _needs_trade_rollback(cls, series, changed_until, history):
        config = series.json_data
        days = config.get("moving_average_number_of_days", 0)
        history_from = cls._checkpoint_history_from(
            series.history_from, series.first_timestamp, config
        )
        start = max(
            parse_datetime(value)
            for value in (series.date_from, history.symbol.date_from, history_from)
            if value is not None
        )
        if days:
            start, _ = adaptive_warmup_bounds(start, config)

        # The correction reaches processed trades or their adaptive warmup.
        if changed_until > start:
            return True
        return bool(days) and history.enables_skipped_day(
            start, series.first_timestamp, days, config["sample_type"]
        )

    def rollback_cache(self, timestamp, timestamp_to):
        """Retain reusable state and discard output dependent on changed inputs."""
        Candle.objects.non_polymorphic().select_for_update().only("pk").get(pk=self.pk)
        first = CandleCache.objects.filter(candle=self).order_by("timestamp").first()
        if first is None:
            return
        history_from = self.get_history_from(first.timestamp, False)
        # The first checkpoint records a usable start inside this series;
        # unrelated trades before the requested range cannot move it backward.
        start = max(history_from, min(timestamp, first.timestamp))
        timestamp = max(timestamp, start)
        previous = self.get_retry_cache(timestamp, timestamp)
        if previous:
            restart = previous.timestamp + timedelta(minutes=previous.frequency)
            data = previous.json_data
        else:
            restart = start
            # Retain the initial state and original phase when no earlier
            # checkpoint survives, including a compacted first day.
            data = self.get_initial_cache(start)
        restart, data = self.get_repair_state(timestamp, restart, data)
        data["history_from"] = history_from
        self.delete_dependent_data(restart, timestamp_to, data)
        # The remaining state ends here even when a later explicit retry starts
        # beyond it. A normal append across a gap has no such restart cache.
        self.write_restart(restart, data)

    def delete_dependent_data(self, restart, timestamp_to, data):
        """Stateful candles depend on every subsequent source partition."""
        delete_from = self.get_retry_timestamp_delete_from(restart, data)
        self.delete_cache_from_boundary(restart)
        CandleData.objects.filter(candle=self, timestamp__gte=delete_from).delete()

    def cache_revision(self):
        return (
            CandleCache.objects.filter(candle=self)
            .order_by("-pk")
            .values_list("pk", flat=True)
            .first()
        )

    def lock_for_write(self, revision):
        """Check inputs under the symbol lock and share compaction's candle lock."""
        Candle.objects.non_polymorphic().select_for_update().only("pk").get(pk=self.pk)
        if self.cache_revision() != revision:
            raise RuntimeError(
                "Candle state changed during aggregation; retry collection"
            )

    def prepare_retry_deletion(self, start, end, data, *, anchor=None):
        """Capture the pending opening before aggregation advances the checkpoint."""
        delete_from = self.get_retry_timestamp_delete_from(start, data)
        return partial(self.on_retry, start, end, timestamp_delete_from=delete_from)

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
        return list(
            self.get_cache_queryset()
            .filter(timestamp__lt=timestamp_to, covered_until__gt=timestamp_from)
            .values_list("pk", flat=True)
        )

    def get_cache_ids_from_boundary(self, timestamp_from: datetime) -> list[int]:
        """Return cache ids whose cached interval extends past timestamp_from."""
        caches = CandleCache.objects.filter(candle=self)
        ids = list(
            caches.filter(timestamp__gte=timestamp_from).values_list("pk", flat=True)
        )
        # Cache intervals do not overlap. Only the preceding positive-length
        # interval can cross this boundary; use the series/timestamp index.
        previous = (
            caches.filter(timestamp__lt=timestamp_from, frequency__gt=0)
            .order_by("-timestamp")
            .values_list("pk", "timestamp", "frequency")
            .first()
        )
        if previous and previous[1] + timedelta(minutes=previous[2]) > timestamp_from:
            ids.append(previous[0])
        return ids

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

    def has_saved_output(self, start, end):
        return (
            CandleData.objects.filter(
                candle=self, timestamp__gte=start, timestamp__lt=end
            ).exists()
            or self.get_cache_queryset()
            .filter(timestamp__lt=end, covered_until__gt=start)
            .exists()
        )

    def iter_all(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
        include_skipped: bool = False,
    ) -> Generator[tuple[datetime, datetime, TradeData], None, None]:
        """Clip trades to the requested range, stopping at the first excessive gap.

        Collection needs even ineligible slices to check warmups and retry coverage.
        Trade validation status never gates aggregation.
        """
        end = min(timestamp_to, get_min_time(get_current_time(), value="1min"))
        if timestamp_from >= end:
            return
        queryset = (
            TradeData.objects.overlapping(
                self.symbol, timestamp_from, end, (1, 60, 1440)
            )
            .order_by("timestamp")
            .only("timestamp", "frequency", *list(FileData))
        )
        expected = timestamp_from
        for obj in queryset.iterator(chunk_size=100):
            upper = min(obj.timestamp + timedelta(minutes=obj.frequency), end)
            if upper <= expected:
                continue
            if obj.timestamp > expected and not self._allow_gap(
                expected, obj.timestamp, max_gap
            ):
                break
            lower = max(obj.timestamp, expected)
            if lower < upper and (
                include_skipped or self.can_aggregate(lower, upper, max_gap=max_gap)
            ):
                yield lower, upper, obj
            expected = upper

    def _allow_gap(self, start, end, max_gap):
        if max_gap <= timedelta(0):
            logger.warning(
                "Candle %s stopped on TradeData gap: expected next timestamp %s but found %s",
                self,
                start,
                end,
            )
            return False
        gap = end - start
        allowed = gap <= max_gap
        logger.error(
            "Candle %s (%s %s) %s TradeData gap: %s to %s (%s missing minutes; limit %s)",
            self,
            self.symbol.exchange,
            self.symbol.api_symbol,
            "skipping" if allowed else "stopped on oversized",
            start,
            end,
            gap.total_seconds() / 60,
            max_gap,
        )
        return allowed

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
        *,
        anchor=None,
    ) -> dict | None:
        """Return a trade candle when this slice can use one."""
        return None

    def get_partition_action(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
        run: CandleAggregator | None = None,
    ) -> PartitionAction:
        return PartitionAction.AGGREGATE

    def can_aggregate(
        self, timestamp_from, timestamp_to, *, max_gap=timedelta(0), run=None
    ):
        action = self.get_partition_action(
            timestamp_from, timestamp_to, max_gap=max_gap, run=run
        )
        return action is PartitionAction.AGGREGATE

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

    def write_restart(self, timestamp, data):
        """Mark a resumption point without claiming any processed minutes."""
        CandleCache.objects.filter(
            candle=self, timestamp=timestamp, frequency=0
        ).delete()
        return CandleCache.objects.create(
            candle=self, timestamp=timestamp, frequency=0, json_data=data
        )

    def write_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data: dict | None = None,
        data_frame: DataFrame | None = None,
    ) -> None:
        """Replace cache rows in the requested window."""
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
                json_data=data or {},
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

    @staticmethod
    def end_expression():
        """Exclusive end of the checkpoint's coverage, measured in minutes."""
        return F("timestamp") + models.ExpressionWrapper(
            Cast("frequency", models.IntegerField()) * timedelta(minutes=1),
            output_field=models.DurationField(),
        )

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
    incomplete = models.BooleanField(_("incomplete"), default=False)
    extra_data = JSONField(_("extra data"), default=dict)
    objects = CandleDataManager()

    class Meta:
        db_table = "quant_tick_candle_data"
        ordering = ("timestamp", "id")
        verbose_name = verbose_name_plural = _("candle data")
