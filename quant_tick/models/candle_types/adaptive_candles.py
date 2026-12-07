from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd
from django.db.models import QuerySet, Sum
from django.utils.translation import gettext_lazy as _

from quant_tick.constants import Frequency
from quant_tick.lib import get_min_time, parse_datetime

from ..candles import CandleCache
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
    Commands and callbacks require a positive threshold. Repairs require verified
    warmup and target partitions before replacing saved output. Verified quiet
    warmups retain a checkpoint so a later source repair can make the day eligible.
    """

    def get_initial_cache(self, timestamp: datetime) -> dict:
        return {"date": timestamp.date(), "target_value": None, "sample_value": 0}

    def get_repair_start(self, timestamp, *, max_gap):
        """Skip unavailable warmup before the first saved adaptive partition.

        Legacy caches do not distinguish a later command start from skipped
        initial days. Consider only the available prefix connected to the saved
        series; disconnected older history cannot extend its original request.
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
        connected = first
        rows = []
        for lower, frequency in (
            TradeData.objects.overlapping(self.symbol, start, first, (1, 60, 1440))
            .order_by("-timestamp")
            .values_list("timestamp", "frequency")
            .iterator()
        ):
            if lower + timedelta(minutes=frequency) < connected - max_gap:
                break
            connected = min(connected, lower)
            rows.append(lower)
        seen = set()
        for lower in reversed(rows):
            day = get_min_time(lower, "1d")
            candidate = max(day, start, connected)
            if day in seen:
                continue
            seen.add(day)
            if self.has_moving_average_history(
                candidate
            ) or self.has_moving_average_history(candidate, max_gap=max_gap):
                return candidate
        return first

    def get_source_timestamp_from(self, timestamp: datetime, data: dict) -> datetime:
        start = super().get_source_timestamp_from(timestamp, data)
        return get_min_time(start, "1d") - timedelta(
            days=self.json_data["moving_average_number_of_days"]
        )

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
        days = self.json_data["moving_average_number_of_days"]
        delta = pd.Timedelta(f"{days}d")
        ts = get_min_time(timestamp, value="1d") - delta
        return TradeData.objects.filter(
            symbol=self.symbol, timestamp__gte=ts, timestamp__lt=ts + delta
        )

    def get_moving_average_value(self, timestamp: datetime) -> Decimal:
        """Reuse a day's average within this run, rechecking its sources at each write."""
        cached = getattr(self, "_moving_average_values", None)
        day = get_min_time(timestamp, "1d")
        source_ids = getattr(self, "_source_ids", None)
        if cached is not None and day in cached:
            value, sources = cached[day]
            if source_ids is not None:
                source_ids.update(sources)
            return value
        days = self.json_data["moving_average_number_of_days"]
        trade_data = (
            self.get_trade_data_for_moving_average(timestamp)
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
            cached[day] = value, sources
        if source_ids is not None:
            source_ids.update(sources)
        return value

    def has_moving_average_history(
        self, timestamp: datetime, *, max_gap: timedelta = timedelta(0)
    ) -> bool:
        """Require the configured warmup, with complete coverage by default.

        Callbacks permit gaps up to max_gap within the averaging window, while
        requiring history reaching its start. Failed verification is unavailable;
        a repair also needs verification for previously unchecked warmup inputs.
        The average still divides observed activity by the configured days.
        """
        days = self.json_data["moving_average_number_of_days"]
        trade_data = self.get_trade_data_for_moving_average(timestamp)
        invalid = (
            trade_data.exclude(ok=True)
            if self.rebuild_from is not None
            else trade_data.filter(ok=False)
        )
        if invalid.exists():
            return False
        if max_gap > timedelta(0):
            window_end = get_min_time(timestamp, "1d")
            window_start = window_end - timedelta(days=days)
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
        return minutes >= Frequency.DAY * days

    def can_aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> bool:
        """Require usable daily history and a positive adaptive threshold."""
        can_agg = super().can_aggregate(timestamp_from, timestamp_to, max_gap=max_gap)
        return (
            can_agg
            and self.has_moving_average_history(timestamp_from, max_gap=max_gap)
            and self.get_moving_average_value(timestamp_from) > 0
        )

    def can_skip_aggregation(self, timestamp, *, max_gap):
        """A verified quiet warmup deliberately emits no adaptive candles."""
        return (
            self.has_moving_average_history(timestamp)
            and self.get_moving_average_value(timestamp) <= 0
            and not self.get_trade_data_for_moving_average(timestamp)
            .exclude(ok=True)
            .exists()
        )

    def should_aggregate_candle(self, data: dict) -> bool:
        return data["sample_value"] >= data["target_value"]

    class Meta:
        proxy = True
        verbose_name = _("adaptive candle")
        verbose_name_plural = _("adaptive candles")
