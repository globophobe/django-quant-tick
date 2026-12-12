from datetime import datetime, timedelta
from functools import partial

import pandas as pd
from django.db import transaction
from django.db.models import Q
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame

from quant_tick.constants import Frequency
from quant_tick.lib import filter_by_timestamp, iter_chunks, parse_datetime

from ..candles import Candle, CandleCache, CandleData
from ..trades import TradeData


class TimeBasedCandle(Candle):
    """Fixed-window candles.

    All slices retain their next boundary, so gaps and file compaction cannot change
    the series phase. Retries include complete affected windows on that phase.
    If the available source cannot rebuild a saved window in full,
    its candles and checkpoints remain unchanged. Coarser checkpoints retain
    coverage outside the repair, with their terminal state on the surviving tail.
    Trade repairs invalidate affected windows and retain later independent ones.
    A partial rebuild retains its resume point before later saved checkpoints.
    """

    def get_trade_candle(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        trade_data,
        *,
        anchor=None,
    ) -> dict | None:
        """Reuse complete metrics for aligned daily-or-higher slices; otherwise read trades."""
        if self.json_data.get("volume_brackets"):
            return None
        step = pd.Timedelta(self.json_data["window"])
        window_minutes = int(step.total_seconds() / 60)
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
        trade_source = trade_data.get_candle_source_data()
        if trade_source != self.json_data["source_data"]:
            return None
        obj_from = trade_data.timestamp
        obj_to = trade_data.timestamp + pd.Timedelta(f"{trade_data.frequency}min")
        if timestamp_from != obj_from or timestamp_to != obj_to:
            return None
        if timestamp_to > self.get_window_start(timestamp_from, anchor) + step:
            return None
        return dict(payload)

    def get_collection_range(self, timestamp_from, timestamp_to, retry, *, run=None):
        timestamp_from, timestamp_to = self.clamp_timestamp_range(
            timestamp_from, timestamp_to
        ) or (timestamp_to, timestamp_to)
        anchor = self.get_series_anchor()
        if retry:
            step = pd.Timedelta(self.json_data["window"])
            timestamp_from = self.get_window_start(timestamp_from, anchor)
            windows, remainder = divmod(timestamp_to - timestamp_from, step)
            timestamp_to = timestamp_from + (windows + bool(remainder)) * step
        if run is not None:
            run.window_anchor = anchor if anchor is not None else timestamp_from
        return timestamp_from, timestamp_to

    def get_initial_cache(self, timestamp, *, anchor=None):
        return {"next_timestamp": self.get_window_start(timestamp, anchor)}

    def get_cache_data(self, timestamp, data, *, run=None):
        if run and "next" not in data and "next_timestamp" not in data:
            data["next_timestamp"] = self.get_window_start(timestamp, run.window_anchor)
        return data

    def get_series_anchor(self):
        cache = CandleCache.objects.filter(candle=self).order_by("timestamp").first()
        anchor = None
        if cache:
            anchor = parse_datetime(
                cache.json_data.get("next", {}).get("timestamp")
                or cache.json_data.get("next_timestamp")
                or cache.timestamp
            )
        if anchor is None:
            anchor = (
                CandleData.objects.filter(candle=self)
                .order_by("timestamp")
                .values_list("timestamp", flat=True)
                .first()
            )
        return anchor

    def get_window_start(self, timestamp, anchor=None):
        """Extend the original phase in both directions, including quiet windows."""
        if anchor is None:
            anchor = self.get_series_anchor()
        step = pd.Timedelta(self.json_data["window"])
        if anchor is None:
            return pd.Timestamp(timestamp).floor(step)
        return anchor + ((timestamp - anchor) // step) * step

    def initialize(
        self,
        timestamp_from,
        timestamp_to,
        retry=False,
        *,
        max_gap=timedelta(0),
        run=None,
    ):
        start, end, data = super().initialize(
            timestamp_from, timestamp_to, retry, max_gap=max_gap, run=run
        )
        if run is not None:
            run.resume_until = self.get_resume_boundary(start, max_gap)
        anchor = run.window_anchor if run else None
        if retry:
            if not data.get("next"):
                data["next_timestamp"] = self.get_window_start(start, anchor)
            self.check_retry_range(timestamp_from, timestamp_to, start, end, anchor)
        return start, end, data

    def get_resume_boundary(self, start, max_gap):
        caches = CandleCache.objects.filter(candle=self)
        if not caches.filter(timestamp=start, frequency=0).exists():
            return None
        following = (
            caches.filter(timestamp__gt=start, frequency__gt=0)
            .order_by("timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )
        if following is None:
            return None
        connected = TradeData.objects.connected_start(
            self.symbol, start, following, max_gap=max_gap
        )
        return following if connected <= start + max_gap else None

    def check_retry_range(self, timestamp_from, timestamp_to, start, end, anchor):
        step = pd.Timedelta(self.json_data["window"])
        affected = CandleData.objects.filter(
            candle=self, timestamp__gte=timestamp_from, timestamp__lt=timestamp_to
        )
        if affected.filter(
            Q(timestamp__lt=self.get_window_start(start, anchor))
            | Q(timestamp__gt=end - step)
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

    def get_retry_timestamp_from(
        self,
        timestamp_from: datetime,
        cache_end: datetime,
        *,
        max_gap: timedelta = timedelta(0),
        cached: bool = True,
    ) -> datetime:
        """Resume uncached intervening trades; keep covered retries bounded."""
        if cached and cache_end < timestamp_from:
            if (
                self.get_cache_queryset()
                .filter(
                    timestamp__gte=cache_end,
                    timestamp__lte=timestamp_from,
                    covered_until__gt=timestamp_from,
                )
                .exists()
            ):
                return max(cache_end, self.get_window_start(timestamp_from))
            if (
                TradeData.objects.connected_start(
                    self.symbol, cache_end, timestamp_from, max_gap=max_gap
                )
                <= cache_end + max_gap
            ):
                return cache_end
        return timestamp_from

    @transaction.atomic
    def write_cache(
        self,
        timestamp_from,
        timestamp_to,
        data=None,
        data_frame=None,
        *,
        resume_until=None,
    ):
        super().write_cache(timestamp_from, timestamp_to, data, data_frame)
        if resume_until is not None and timestamp_from < timestamp_to < resume_until:
            # A later retained checkpoint must not hide the unfinished rebuild.
            CandleCache.objects.filter(
                candle=self, timestamp=timestamp_to, frequency=0
            ).delete()
            super().write_cache(timestamp_to, timestamp_to, data)

    def get_repair_state(self, timestamp, restart, data):
        """Reuse partial totals only within the first changed window."""
        if not data.get("next"):
            following = (
                CandleCache.objects.filter(candle=self, timestamp__gte=restart)
                .order_by("timestamp")
                .values_list("timestamp", flat=True)
                .first()
            )
            if following is not None:
                # Independent fixed windows may have been collected after a gap.
                restart = max(restart, min(timestamp, following))
                data["next_timestamp"] = self.get_window_start(restart)
        start = self.get_window_start(timestamp)
        if start >= restart:
            return start, self.get_initial_cache(start)
        return restart, data

    def delete_dependent_data(self, restart, timestamp_to, data):
        """Preserve fixed windows and checkpoint coverage beyond the changed inputs."""
        end = self.get_window_start(timestamp_to - timedelta(microseconds=1))
        end += pd.Timedelta(self.json_data["window"])
        self.on_retry(restart, end)

    def prepare_retry_deletion(self, start, end, data, *, anchor=None):
        delete_from = self.get_window_start(start, anchor)
        return partial(self.on_retry, start, end, timestamp_delete_from=delete_from)

    def get_max_timestamp_to(
        self, timestamp_from: datetime, timestamp_to: datetime
    ) -> datetime:
        """Clamp timestamp_to to the last complete window."""
        step = pd.Timedelta(self.json_data["window"])
        return timestamp_from + ((timestamp_to - timestamp_from) // step) * step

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

        for window_from, window_to in iter_chunks(ts_from, max_ts_to, window):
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
            if "next" not in cache_data:
                cache_data["next_timestamp"] = cache_ts_from
        else:
            cache_data["next_timestamp"] = ts_to

        return data, cache_data

    @transaction.atomic
    def on_retry(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        timestamp_delete_from: datetime | None = None,
    ) -> None:
        """Delete cache and candle data for the retry window."""
        overlapping = CandleCache.objects.filter(candle=self).filter(
            Q(pk__in=self.get_overlapping_cache_ids(timestamp_from, timestamp_to))
            | Q(
                frequency=0,
                timestamp__gte=timestamp_from,
                timestamp__lt=timestamp_to,
            )
        )
        retained = []
        for cache in overlapping:
            end = cache.timestamp + pd.Timedelta(minutes=cache.frequency)
            if cache.timestamp < timestamp_from:
                data = self.get_initial_cache(timestamp_from)
                if "history_from" in cache.json_data:
                    data["history_from"] = cache.json_data["history_from"]
                retained.append(
                    CandleCache(
                        candle=self,
                        timestamp=cache.timestamp,
                        frequency=int(
                            (timestamp_from - cache.timestamp).total_seconds() / 60
                        ),
                        json_data=data,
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
        delete_from = timestamp_delete_from or self.get_window_start(timestamp_from)
        CandleData.objects.filter(
            candle=self,
            timestamp__gte=delete_from,
            timestamp__lt=timestamp_to,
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
