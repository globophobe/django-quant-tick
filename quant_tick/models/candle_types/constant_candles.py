from datetime import date, datetime, timedelta
from itertools import repeat

import pandas as pd
from django.db import transaction
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame

from quant_tick.constants import Frequency
from quant_tick.lib import parse_datetime

from ..candles import Candle, CandleCache, CandleData
from ..trades import TradeData


class ConstantCandle(Candle):
    """Close a candle when its running total reaches target_value.

    The total measures ticks, quote volume or physical quantity. The trade
    that crosses the threshold belongs entirely to the closing candle.
    A calendar reset emits any unfinished candle before starting a new
    total for the day, week, month, quarter or year.
    """

    def get_initial_cache(self, timestamp: datetime, *, anchor=None) -> dict:
        cache = {}
        if "cache_reset" in self.json_data:
            cache["date"] = timestamp.date()
        cache["sample_value"] = 0
        return cache

    @classmethod
    def get_cache_reset_period(cls, timestamp: date, cache_reset: object) -> object:
        """Return the first date in the configured reset period."""
        if cache_reset in (Frequency.DAY, Frequency.DAY.value):
            return timestamp
        if cache_reset in (Frequency.WEEK, Frequency.WEEK.value):
            return timestamp - timedelta(days=timestamp.weekday())

        token = str(cache_reset).strip().lower().replace("_", "-")
        if token in ("day", "daily", "1d"):
            return timestamp
        if token in ("week", "weekly", "1w"):
            return timestamp - timedelta(days=timestamp.weekday())
        if token in ("month", "monthly", "1mo"):
            return timestamp.replace(day=1)
        if token in ("quarter", "quarterly", "1q"):
            return timestamp.replace(month=((timestamp.month - 1) // 3) * 3 + 1, day=1)
        if token in ("year", "yearly", "annual", "annually", "1y"):
            return timestamp.replace(month=1, day=1)
        return None

    @staticmethod
    def get_cache_date(value: object) -> date | None:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        return None

    def get_cache_data(self, timestamp: datetime, data: dict, *, run=None) -> dict:
        """Reset cache at configured calendar boundaries."""
        if self.should_reset_cache(timestamp, data):
            data = self.get_initial_cache(timestamp)
        return data

    def get_rollback_state(self, timestamp, restart, data):
        """Consume remaining prior-period trades before resetting running totals."""
        if self.should_reset_cache(timestamp, data):
            boundary = parse_datetime(
                self.get_cache_reset_period(
                    timestamp.date(), self.json_data["cache_reset"]
                )
            )
            if TradeData.objects.overlapping(
                self.symbol, restart, boundary, (1, 60, 1440)
            ).exists():
                return restart, data
            pending = data.get("next")
            if (
                pending
                and not CandleData.objects.filter(
                    candle=self, timestamp=pending["timestamp"], incomplete=True
                ).exists()
            ):
                # Let the normal boundary flush emit the still-open prior period.
                return boundary, data
            restart = boundary
            data = self.get_initial_cache(restart)
        return restart, data

    def get_retry_timestamp_delete_from(self, timestamp_from, cache_data):
        if self.should_reset_cache(timestamp_from, cache_data or {}):
            return timestamp_from
        return super().get_retry_timestamp_delete_from(timestamp_from, cache_data)

    def get_retry_cache(self, timestamp_from, timestamp_to):
        cache = super().get_retry_cache(timestamp_from, timestamp_to)
        latest_pending = None
        while cache is not None:
            restart = cache.timestamp + timedelta(minutes=cache.frequency)
            restart, data = self.get_rollback_state(
                timestamp_from, restart, cache.json_data
            )
            pending = data.get("next")
            if not pending or self.should_reset_cache(restart, data):
                break
            opening = parse_datetime(pending["timestamp"])
            matches = list(
                CandleData.objects.filter(candle=self, timestamp=opening).values_list(
                    "pk", flat=True
                )[:2]
            )
            if not matches:
                break
            if len(matches) == 1:
                if latest_pending is None:
                    latest_pending = (
                        CandleCache.objects.filter(candle=self)
                        .order_by("-timestamp")
                        .values_list("json_data__next", flat=True)
                        .first()
                    ) or {}
                if (
                    not latest_pending.get("timestamp")
                    or parse_datetime(latest_pending["timestamp"]) != opening
                ):
                    # The one saved bar is this pending candle's later completion.
                    break
            # A separate completed bar shares this opening, so rebuild it too.
            cache = super().get_retry_cache(opening, timestamp_to)
        return cache

    def should_reset_cache(self, timestamp: datetime, data: dict) -> bool:
        """Whether cache_reset requires a new running total."""
        cache_reset = self.json_data.get("cache_reset")
        cache_date = self.get_cache_date(data.get("date"))
        if cache_date is None:
            return False
        current_period = self.get_cache_reset_period(timestamp.date(), cache_reset)
        cache_period = self.get_cache_reset_period(cache_date, cache_reset)
        return current_period is not None and current_period != cache_period

    def aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data_frame: DataFrame,
        cache_data: dict,
        trade_candle: dict | None = None,
    ) -> tuple[list, dict | None]:
        """Aggregate threshold-based candles over one trade-data slice."""
        data_frame = self._preprocess_data(data_frame, cache_data)

        start = 0
        data = []
        if len(data_frame):
            sample_type = self.json_data["sample_type"]
            total_key = "total" + sample_type.title()
            if total_key in data_frame:
                samples = data_frame[total_key]
            elif sample_type == "ticks":
                samples = (
                    data_frame.ticks.fillna(1)
                    if "ticks" in data_frame
                    else repeat(1, len(data_frame))
                )
            else:
                samples = data_frame[sample_type]
            for index, sample_value in enumerate(samples):
                cache_data["sample_value"] += sample_value
                if self.should_aggregate_candle(cache_data):
                    df = data_frame.iloc[start : index + 1]
                    candle = self._aggregate_candle(df)
                    if "next" in cache_data:
                        previous = cache_data.pop("next")
                        if "open" in previous:
                            candle = self._merge_cache(previous, candle)
                    data.append(candle)
                    cache_data["sample_value"] = 0
                    start = index + 1

        is_last_row = start == len(data_frame)
        if not is_last_row:
            df = data_frame.iloc[start:]
            cache_data = self._get_next_cache(df, cache_data)

        data, cache_data = self.get_incomplete_candle(timestamp_to, data, cache_data)
        return data, cache_data

    def should_aggregate_candle(self, data: dict) -> bool:
        return data["sample_value"] >= self.json_data["target_value"]

    def on_retry(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        timestamp_delete_from: datetime | None = None,
    ) -> None:
        """Delete all stateful cache and CandleData from the retry boundary."""
        timestamp_delete_from = timestamp_delete_from or timestamp_from
        with transaction.atomic():
            self.delete_cache_from_boundary(timestamp_from)
            CandleData.objects.filter(
                candle=self, timestamp__gte=timestamp_delete_from
            ).delete()

    def get_incomplete_candle(
        self, timestamp: datetime, data: list, cache_data: dict
    ) -> tuple[list, dict]:
        """Flush observed trades at a reset boundary before discarding the cache.

        Called after each slice and before the next slice's cache reset, since
        missing partitions can skip the final slice of a calendar period.
        """
        ts = timestamp + pd.Timedelta("1us")
        if self.should_reset_cache(ts, cache_data) and "next" in cache_data:
            candle = cache_data.pop("next")
            candle["incomplete"] = True
            data.append(candle)
        return data, cache_data

    class Meta:
        proxy = True
        verbose_name = _("constant candle")
        verbose_name_plural = _("constant candles")
