from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal

from django.db.models import QuerySet, Sum
from django.utils.translation import gettext_lazy as _

from quant_tick.constants import Frequency, PartitionAction
from quant_tick.lib import parse_datetime
from quant_tick.lib.candles import adaptive_warmup_bounds

from ..trades import TradeData
from .constant_candles import ConstantCandle


@dataclass
class DailyTarget:
    day: date
    value: Decimal
    source_ids: set[int]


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

    def get_initial_cache(self, timestamp: datetime, *, anchor=None) -> dict:
        return {"date": timestamp.date(), "target_value": None, "sample_value": 0}

    def get_source_timestamp_from(self, timestamp: datetime, data: dict) -> datetime:
        # An unfinished candle can depend on a target from before the resume day.
        reference = super().get_source_timestamp_from(timestamp, data)
        start, _ = adaptive_warmup_bounds(reference, self.json_data)
        return start

    def get_cache_data(self, timestamp: datetime, data: dict, *, run=None) -> dict:
        """Refresh cache target for the current day."""
        data = super().get_cache_data(timestamp, data)
        day = timestamp.date()
        if data["date"] != day or data["target_value"] is None:
            data["date"] = day
            data["target_value"] = self.get_moving_average_value(timestamp, run=run)
        return data

    def get_trade_data_for_moving_average(self, timestamp: datetime) -> QuerySet:
        """Get daily trade data for the moving-average window."""
        start, end = adaptive_warmup_bounds(timestamp, self.json_data)
        return TradeData.objects.filter(
            symbol=self.symbol, timestamp__gte=start, timestamp__lt=end
        )

    def get_moving_average_value(self, timestamp: datetime, *, run=None) -> Decimal:
        """Reuse the daily target, rechecking its inputs on each write."""
        timestamp = parse_datetime(timestamp)
        target = run.daily_target if run else None
        if target is None or target.day != timestamp.date():
            target = self._calculate_target(timestamp)
        if run is not None:
            run.daily_target = target
            run.source_ids.update(target.source_ids)
        return target.value

    def _calculate_target(self, timestamp: datetime) -> DailyTarget:
        days = self.json_data["moving_average_number_of_days"]
        trade_data = self.get_trade_data_for_moving_average(timestamp).order_by(
            "-timestamp"
        )
        sample_type = self.json_data["sample_type"]
        total = Decimal(0)
        source_ids = set()
        for pk, data in trade_data.values_list("pk", "json_data"):
            source_ids.add(pk)
            if data is not None:
                total += data["candle"][sample_type]
        value = total / days / self.json_data["target_candles_per_day"]
        return DailyTarget(timestamp.date(), value, source_ids)

    def has_moving_average_history(
        self, timestamp: datetime, *, max_gap: timedelta = timedelta(0), run=None
    ) -> bool:
        """Require the configured warmup, with complete coverage by default.

        Callbacks permit gaps up to max_gap within the averaging window, while
        requiring history reaching its start. Trade validation is diagnostic and
        does not change warmup eligibility for ordinary collection or repairs.
        The average still divides observed activity by the configured days.
        """
        trade_data = self.get_trade_data_for_moving_average(timestamp)
        if max_gap > timedelta(0):
            window_start, window_end = adaptive_warmup_bounds(timestamp, self.json_data)
            if not self._history_reaches(window_start, run):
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
        days = self.json_data["moving_average_number_of_days"]
        return minutes >= Frequency.DAY * days

    def _history_reaches(self, start, run):
        # Eligibility can depend on a trade older than the averaging window.
        anchor = run.history_anchor if run else self.get_history_anchor()
        available = anchor is not None and anchor[1] <= start
        if run is not None:
            if available:
                run.source_ids.add(anchor[0])
            else:
                run.missing_history_through = start
        return available

    def get_partition_action(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
        run=None,
    ) -> PartitionAction:
        """A positive target can use gap tolerance. Quiet checkpoints need full coverage."""
        available = self.has_moving_average_history(
            timestamp_from, max_gap=max_gap, run=run
        )
        target = None
        if available:
            target = self.get_moving_average_value(timestamp_from, run=run)
            if target > 0:
                return PartitionAction.AGGREGATE

        complete = (
            self.has_moving_average_history(timestamp_from)
            if max_gap > timedelta(0)
            else available
        )
        if not complete:
            return PartitionAction.SKIP
        if target is None:
            target = self.get_moving_average_value(timestamp_from, run=run)
        return PartitionAction.CHECKPOINT if target <= 0 else PartitionAction.SKIP

    def should_aggregate_candle(self, data: dict) -> bool:
        return data["sample_value"] >= data["target_value"]

    class Meta:
        proxy = True
        verbose_name = _("adaptive candle")
        verbose_name_plural = _("adaptive candles")
