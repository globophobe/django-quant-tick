from datetime import datetime

import pandas as pd
from django.db import transaction
from django.db.models import Q
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame

from quant_tick.constants import Frequency
from quant_tick.lib import filter_by_timestamp, get_min_time, iter_window
from quant_tick.lib.candles import variance_prices

from ..candles import Candle, CandleCache, CandleData


class TimeBasedCandle(Candle):
    """Fixed-window candles.

    Retries include complete affected windows, using the saved opening boundary
    when present. If the available source cannot rebuild a saved window in full,
    its candles and checkpoints remain unchanged. Coarser checkpoints retain
    coverage outside the repair, with their terminal state on the surviving tail.
    """

    def get_trade_candle(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        trade_data,
    ) -> dict | None:
        """Reuse complete metrics for aligned daily-or-higher slices; otherwise read trades."""
        if self.json_data.get("volume_brackets"):
            return None
        window = self.json_data["window"]
        window_minutes = int(pd.Timedelta(window).total_seconds() / 60)
        if window_minutes < Frequency.DAY:
            return None
        if self.json_data.get("min_volume_exponent") != 1:
            return None
        if self.json_data.get("min_notional_exponent") != 1:
            return None
        if trade_data.json_data is None or "candle" not in trade_data.json_data:
            return None
        payload = trade_data.json_data["candle"]
        if not {
            "realizedVariance",
            "roundVolume",
            "roundBuyVolume",
            "roundVolumeSumNotional",
            "roundBuyVolumeSumNotional",
            "roundNotional",
            "roundBuyNotional",
            "roundNotionalSumVolume",
            "roundBuyNotionalSumVolume",
        }.issubset(payload):
            return None
        try:
            variance_prices(payload)
        except ValueError:
            return None
        trade_source = trade_data.get_candle_source_data()
        if trade_source != self.json_data["source_data"]:
            return None
        obj_from = trade_data.timestamp
        obj_to = trade_data.timestamp + pd.Timedelta(f"{trade_data.frequency}min")
        if timestamp_from != obj_from or timestamp_to != obj_to:
            return None
        return dict(payload)

    def get_collection_range(self, timestamp_from, timestamp_to, retry):
        if not retry:
            return timestamp_from, timestamp_to
        window = self.json_data["window"]
        step = pd.Timedelta(window)
        previous = (
            CandleData.objects.filter(
                candle=self,
                timestamp__gt=timestamp_from - step,
                timestamp__lte=timestamp_from,
            )
            .order_by("-timestamp")
            .first()
        )
        start = (
            previous.timestamp
            if previous
            else pd.Timestamp(timestamp_from).floor(window)
        )
        if previous is None:
            cache = self.get_candle_cache(timestamp_from, timestamp_to, retry=True)
            pending = cache.json_data.get("next", {}) if cache else {}
            if (
                pending.get("timestamp")
                and pending["timestamp"] + step > timestamp_from
            ):
                start = pending["timestamp"]
        windows, remainder = divmod(timestamp_to - start, step)
        end = start + (windows + bool(remainder)) * step
        return start, end

    def initialize(self, timestamp_from, timestamp_to, retry=False, **kwargs):
        start, end, data = super().initialize(
            timestamp_from, timestamp_to, retry, **kwargs
        )
        if retry:
            step = pd.Timedelta(self.json_data["window"])
            affected = CandleData.objects.filter(
                candle=self, timestamp__gte=timestamp_from, timestamp__lt=timestamp_to
            )
            if affected.filter(
                Q(timestamp__lt=start) | Q(timestamp__gt=end - step)
            ).exists():
                raise ValueError("Candle retry cannot rebuild a complete saved window")
            for cache in CandleCache.objects.filter(
                pk__in=self.get_overlapping_cache_ids(timestamp_from, timestamp_to)
            ).only("timestamp", "frequency"):
                cache_end = cache.timestamp + pd.Timedelta(minutes=cache.frequency)
                if (
                    max(cache.timestamp, timestamp_from) < start
                    or min(cache_end, timestamp_to) > end
                ):
                    raise ValueError(
                        "Candle retry cannot rebuild a complete saved checkpoint"
                    )
        return start, end, data

    def get_retry_timestamp_from(
        self, timestamp_from: datetime, cache_end: datetime
    ) -> datetime:
        """Return timestamp for retry."""
        return timestamp_from

    def get_max_timestamp_to(
        self, timestamp_from: datetime, timestamp_to: datetime
    ) -> datetime:
        """Clamp timestamp_to to the last complete window."""
        window = self.json_data["window"]
        total_minutes = pd.Timedelta(window).total_seconds() / Frequency.HOUR
        delta = pd.Timedelta(f"{total_minutes}min")
        ts_to = get_min_time(timestamp_from, value="1h")
        while ts_to + delta <= timestamp_to:
            ts_to += delta
        return ts_to

    def aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data_frame: DataFrame,
        cache_data: dict | None = None,
        trade_candle: dict | None = None,
    ) -> tuple[list, dict | None]:
        """Aggregate complete windows and keep any remainder in cache."""
        cache_data = cache_data or {}
        data = []
        window = self.json_data["window"]
        data_frame = self._preprocess_data(data_frame, cache_data)
        if "next" in cache_data:
            ts_from = cache_data["next"]["timestamp"]
        elif "next_timestamp" in cache_data:
            ts_from = cache_data.pop("next_timestamp")
        else:
            ts_from = timestamp_from

        max_ts_to = self.get_max_timestamp_to(ts_from, timestamp_to)
        ts_to = None

        for window_from, window_to in iter_window(ts_from, max_ts_to, window):
            ts_to = window_to
            candle = None
            # A gap may leave older windows pending; the summary belongs only
            # to the window containing this partition.
            if trade_candle is not None and window_from <= timestamp_from < window_to:
                candle = dict(trade_candle)
                candle["timestamp"] = window_from
            elif not data_frame.empty:
                df = filter_by_timestamp(data_frame, window_from, window_to)
                if len(df):
                    candle = self._aggregate_candle(df, timestamp=window_from)

            if candle is not None:
                if "next" in cache_data:
                    previous = cache_data.pop("next")
                    if "open" in previous:
                        candle = self._merge_cache(previous, candle)
                data.append(candle)
            elif "next" in cache_data:
                candle = cache_data.pop("next")
                data.append(candle)
        # Handle incomplete window
        could_not_iterate = ts_to is None
        could_not_complete = ts_to and ts_to != timestamp_to

        if could_not_iterate or could_not_complete:
            cache_ts_from = ts_from if could_not_iterate else ts_to
            if trade_candle is not None:
                values = dict(trade_candle)
                values["timestamp"] = cache_ts_from
                if "next" in cache_data:
                    previous_values = cache_data.pop("next")
                    cache_data["next"] = self._merge_cache(previous_values, values)
                else:
                    cache_data["next"] = values
            elif not data_frame.empty:
                cache_df = filter_by_timestamp(data_frame, cache_ts_from, timestamp_to)
                if len(cache_df):
                    cache_data = self._get_next_cache(
                        cache_df, cache_data, timestamp=cache_ts_from
                    )

        self._completed_window_end = ts_to
        return data, cache_data

    @transaction.atomic
    def on_retry(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        timestamp_delete_from: datetime | None = None,
    ) -> None:
        """Delete cache and candle data for the retry window."""
        overlapping = CandleCache.objects.filter(
            pk__in=self.get_overlapping_cache_ids(timestamp_from, timestamp_to)
        )
        retained = []
        for cache in overlapping:
            end = cache.timestamp + pd.Timedelta(minutes=cache.frequency)
            if cache.timestamp < timestamp_from:
                retained.append(
                    CandleCache(
                        candle=self,
                        timestamp=cache.timestamp,
                        frequency=int(
                            (timestamp_from - cache.timestamp).total_seconds() / 60
                        ),
                        json_data=self.get_initial_cache(timestamp_from),
                    )
                )
            if end > timestamp_to:
                retained.append(
                    CandleCache(
                        candle=self,
                        timestamp=timestamp_to,
                        frequency=int((end - timestamp_to).total_seconds() / 60),
                        json_data=cache.json_data,
                    )
                )
        overlapping.delete()
        CandleCache.objects.bulk_create(retained)
        CandleData.objects.filter(
            candle=self, timestamp__gte=timestamp_from, timestamp__lt=timestamp_to
        ).delete()

    def write_data(
        self, timestamp_from: datetime, timestamp_to: datetime, json_data: list[dict]
    ) -> None:
        """Replace the requested range and older windows completed across a gap."""
        with transaction.atomic():
            CandleData.objects.filter(candle=self).filter(
                Q(timestamp__gte=timestamp_from, timestamp__lt=timestamp_to)
                | Q(timestamp__in=[row["timestamp"] for row in json_data])
            ).delete()
            data = []
            for j in json_data:
                data.append(CandleData.objects.from_data(self, j))
            CandleData.objects.bulk_create(data)

    class Meta:
        proxy = True
        verbose_name = _("time based candle")
        verbose_name_plural = _("time based candles")
