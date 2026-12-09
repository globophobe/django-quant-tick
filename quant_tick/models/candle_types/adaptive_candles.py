from datetime import datetime, timedelta
from decimal import Decimal

from django.db.models import QuerySet, Sum
from django.utils.translation import gettext_lazy as _

from quant_tick.lib import parse_datetime

from ..candles import CandleCache, adaptive_warmup_bounds
from ..trades import TradeData
from .constant_candles import ConstantCandle


class AdaptiveCandle(ConstantCandle):
    """Moving-average threshold candles.

    These candles recompute `target_value` from recent daily activity and
    `target_candles_per_day`, so the threshold adapts with market activity.
    Example: if a 7-day average volume is 240,000 and the target is 24
    candles per day, each candle closes at 10,000 volume.
    Historical trade repairs rewind the series so the daily targets are computed
    again from repaired inputs. Ordinary resumes reuse the saved current target.
    Commands and callbacks require a positive threshold. Warmups and target
    partitions use available trades regardless of validation status. Quiet
    warmups retain a checkpoint so a later source repair can make the day eligible.
    """

    def get_initial_cache(self, timestamp: datetime) -> dict:
        return {"date": timestamp.date(), "target_value": None, "sample_value": 0}

    def get_repair_start(self, timestamp, *, max_gap):
        """Rewind unknown legacy bounds through their connected source prefix.

        The normal collector decides warmup eligibility after the trade write.
        Disconnected older history cannot extend the original request.
        """
        first = (
            CandleCache.objects.filter(candle=self)
            .order_by("timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )
        start = max(
            [timestamp]
            + [
                parse_datetime(value)
                for value in (self.date_from, self.symbol.date_from)
                if value is not None
            ]
        )
        if first is None or start >= first:
            return start
        return TradeData.objects.connected_start(
            self.symbol, start, first, max_gap=max_gap
        )

    def get_source_timestamp_from(self, timestamp: datetime, data: dict) -> datetime:
        # An unfinished candle can depend on a target from before the resume day.
        reference = super().get_source_timestamp_from(timestamp, data)
        start, _ = adaptive_warmup_bounds(reference, self.json_data)
        return start

    def get_cache_data(self, timestamp: datetime, data: dict) -> dict:
        """Refresh cache target for the current day."""
        data = super().get_cache_data(timestamp, data)
        date = timestamp.date()
        is_same_day = data["date"] == date
        has_target_value = data["target_value"] is not None
        if not is_same_day or not has_target_value:
            data["date"] = timestamp.date()
            data["target_value"] = self.get_moving_average_value(timestamp)
        return data

    def get_trade_data_for_moving_average(self, timestamp: datetime) -> QuerySet:
        """Get daily trade data for the moving-average window."""
        return self._warmup_trades(*adaptive_warmup_bounds(timestamp, self.json_data))

    def _warmup_trades(self, start, end):
        return TradeData.objects.filter(
            symbol=self.symbol, timestamp__gte=start, timestamp__lt=end
        )

    def get_moving_average_value(self, timestamp: datetime) -> Decimal:
        return self._average_for_window(
            *adaptive_warmup_bounds(timestamp, self.json_data)
        )

    def _average_for_window(self, start, end):
        """Reuse a day's average within this run, rechecking its sources at each write."""
        cached = getattr(self, "_moving_average_values", None)
        source_ids = getattr(self, "_source_ids", None)
        if cached is not None and end in cached:
            value, sources = cached[end]
            if source_ids is not None:
                source_ids.update(sources)
            return value
        days = self.json_data["moving_average_number_of_days"]
        trade_data = (
            self._warmup_trades(start, end)
            .values("pk", "timestamp", "frequency", "json_data")
            .order_by("-timestamp")
        )
        sample_type = self.json_data["sample_type"]
        total = Decimal(0)
        sources = {}
        for row in trade_data:
            sources[row["pk"]] = row["timestamp"] + timedelta(minutes=row["frequency"])
            if row["json_data"] is not None:
                total += row["json_data"]["candle"][sample_type]
        value = total / days / self.json_data["target_candles_per_day"]
        if cached is not None:
            cached.clear()
            cached[end] = value, sources
        if source_ids is not None:
            source_ids.update(sources)
        return value

    def has_moving_average_history(
        self, timestamp: datetime, *, max_gap: timedelta = timedelta(0)
    ) -> bool:
        return self._has_warmup_coverage(
            *adaptive_warmup_bounds(timestamp, self.json_data), max_gap=max_gap
        )

    def _has_warmup_coverage(self, window_start, window_end, *, max_gap):
        """Require the configured warmup, with complete coverage by default.

        Callbacks permit gaps up to max_gap within the averaging window, while
        requiring history reaching its start. Trade validation is diagnostic and
        does not change warmup eligibility for ordinary collection or repairs.
        The average still divides observed activity by the configured days.
        """
        trade_data = self._warmup_trades(window_start, window_end)
        if max_gap > timedelta(0):
            anchor = self.get_history_anchor()
            available = anchor is not None and anchor[1] <= window_start
            # The existence check can depend on a partition older than the average.
            # Retain it only until the prepared write has rechecked its inputs.
            checks = getattr(self, "_warmup_history", None)
            if checks is not None:
                checks.setdefault(window_start, available)
            if available and getattr(self, "_source_ids", None) is not None:
                self._source_ids[anchor[0]] = window_start
            if not available:
                return False
            covered_until = window_start
            for row_from, frequency in trade_data.order_by("timestamp").values_list(
                "timestamp", "frequency"
            ):
                if row_from - covered_until > max_gap:
                    return False
                covered_until = max(
                    covered_until, row_from + timedelta(minutes=frequency)
                )
            return window_end - covered_until <= max_gap
        minutes = trade_data.aggregate(minutes=Sum("frequency"))["minutes"] or 0
        return timedelta(minutes=minutes) >= window_end - window_start

    def can_aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> bool:
        """Require usable daily history and a positive adaptive threshold."""
        if not super().can_aggregate(timestamp_from, timestamp_to, max_gap=max_gap):
            return False
        start, end = adaptive_warmup_bounds(timestamp_from, self.json_data)
        return (
            self._has_warmup_coverage(start, end, max_gap=max_gap)
            and self._average_for_window(start, end) > 0
        )

    def can_skip_aggregation(self, timestamp, *, max_gap):
        """A nonpositive observed warmup emits no adaptive candles."""
        start, end = adaptive_warmup_bounds(timestamp, self.json_data)
        return (
            self._has_warmup_coverage(start, end, max_gap=timedelta(0))
            and self._average_for_window(start, end) <= 0
        )

    def should_aggregate_candle(self, data: dict) -> bool:
        return data["sample_value"] >= data["target_value"]

    class Meta:
        proxy = True
        verbose_name = _("adaptive candle")
        verbose_name_plural = _("adaptive candles")
