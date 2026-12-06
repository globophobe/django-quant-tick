from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd
from django.db.models import QuerySet, Sum
from django.utils.translation import gettext_lazy as _

from quant_tick.constants import Frequency
from quant_tick.lib import get_min_time

from ..trades import TradeData
from .constant_candles import ConstantCandle


class AdaptiveCandle(ConstantCandle):
    """Moving-average threshold candles.

    These candles recompute `target_value` from recent daily activity and
    `target_candles_per_day`, so the threshold adapts with market activity.
    Example: if a 7-day average volume is 240,000 and the target is 24
    candles per day, each candle closes at 10,000 volume.
    Pending candles retain each day's applied target so a later-day resume can
    revalidate the earlier warmup if its source partitions change. Its coverage
    must still satisfy the callback's gap tolerance even if lost quiet partitions
    leave the numerical target unchanged.
    """

    def get_initial_cache(self, timestamp: datetime) -> dict:
        return {"date": timestamp.date(), "target_value": None, "sample_value": 0}

    def get_source_timestamp_from(self, timestamp: datetime, data: dict) -> datetime:
        start = super().get_source_timestamp_from(timestamp, data)
        return get_min_time(start, "1d") - timedelta(
            days=self.json_data["moving_average_number_of_days"]
        )

    def get_retained_source_ids(self, timestamp, data, source_ids, raw_from):
        warmup_end = get_min_time(pd.Timestamp(data["date"], tz=timestamp.tzinfo), "1d")
        warmup_start = self.get_source_timestamp_from(raw_from, data)
        return {
            key: end
            for key, end in source_ids.items()
            if end > raw_from or warmup_start < end <= warmup_end
        }

    def validate_cached_inputs(
        self, timestamp: datetime, data: dict, *, max_gap: timedelta = timedelta(0)
    ) -> None:
        earliest = data.get("next", {}).get("timestamp", data.get("date"))
        targets = data.get("targets", {str(data.get("date")): data.get("target_value")})
        for day, value in targets.items():
            if value is None or str(day) < str(earliest)[:10]:
                continue
            boundary = pd.Timestamp(day, tz=timestamp.tzinfo)
            if (
                not self.has_moving_average_history(boundary, max_gap=max_gap)
                or self.get_moving_average_value(boundary) != value
            ):
                raise ValueError("Adaptive threshold history changed; retry collection")

    def get_cache_data(self, timestamp: datetime, data: dict) -> dict:
        """Refresh cache target for the current day."""
        data = super().get_cache_data(timestamp, data)
        date = timestamp.date()
        is_same_day = data["date"] == date
        has_target_value = data["target_value"] is not None
        if not is_same_day or not has_target_value:
            data["date"] = timestamp.date()
            data["target_value"] = self.get_moving_average_value(timestamp)
        earliest = data.get("next", {}).get("timestamp", timestamp).date()
        data["targets"] = {
            day: value
            for day, value in data.get("targets", {}).items()
            if day >= earliest.isoformat()
        }
        data["targets"][date.isoformat()] = data["target_value"]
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
        """Get the current adaptive threshold."""
        days = self.json_data["moving_average_number_of_days"]
        trade_data = (
            self.get_trade_data_for_moving_average(timestamp)
            .values("pk", "timestamp", "frequency", "json_data")
            .order_by("-timestamp")
        )
        sample_type = self.json_data["sample_type"]
        total = Decimal(0)
        source_ids = getattr(self, "_source_ids", None)
        for row in trade_data:
            if source_ids is not None:
                source_ids[row["pk"]] = row["timestamp"] + timedelta(
                    minutes=row["frequency"]
                )
            if row["json_data"] is not None:
                total += row["json_data"]["candle"][sample_type]
        return total / days / self.json_data["target_candles_per_day"]

    def has_moving_average_history(
        self, timestamp: datetime, *, max_gap: timedelta = timedelta(0)
    ) -> bool:
        """Require the configured warmup, with complete coverage by default.

        Callbacks permit gaps up to max_gap within the averaging window, while
        requiring history reaching its start and a positive observed threshold.
        The average still divides observed activity by the configured days.
        """
        days = self.json_data["moving_average_number_of_days"]
        trade_data = self.get_trade_data_for_moving_average(timestamp)
        if max_gap > timedelta(0):
            window_end = get_min_time(timestamp, "1d")
            window_start = window_end - timedelta(days=days)
            if not TradeData.objects.filter(
                symbol=self.symbol, timestamp__lte=window_start
            ).exists():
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
            if window_end - covered_until > max_gap:
                return False
            return self.get_moving_average_value(timestamp) > 0
        minutes = trade_data.aggregate(minutes=Sum("frequency"))["minutes"] or 0
        return minutes >= Frequency.DAY * days

    def can_aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> bool:
        """Require enough daily history to compute the adaptive threshold."""
        can_agg = super().can_aggregate(timestamp_from, timestamp_to, max_gap=max_gap)
        return can_agg and self.has_moving_average_history(
            timestamp_from, max_gap=max_gap
        )

    def should_aggregate_candle(self, data: dict) -> bool:
        return data["sample_value"] >= data["target_value"]

    class Meta:
        proxy = True
        verbose_name = _("adaptive candle")
        verbose_name_plural = _("adaptive candles")
