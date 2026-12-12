from collections.abc import Generator
from datetime import datetime

from quant_tick.constants import RETRY_INDETERMINATE, Frequency, TradeDataRetry
from quant_tick.lib import (
    get_current_time,
    get_existing,
    get_min_time,
    has_timestamps,
    iter_missing,
    iter_timeframe,
    parse_datetime,
)
from quant_tick.models.symbols import Symbol
from quant_tick.models.trades import TradeData


class TradeDataIterator:
    """Plan trade fetches in whole UTC minutes.

    Round partial request edges outward. Hourly fetches stop at the start
    of the current minute.
    """

    def __init__(self, symbol: Symbol) -> None:
        self.symbol = symbol

    def get_max_timestamp_to(self) -> datetime:
        return get_min_time(get_current_time(), value="1min")

    def iter_all(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: TradeDataRetry = False,
    ) -> Generator[tuple[datetime, datetime], None, None]:
        """Yield missing ranges newest first, splitting at hour boundaries."""
        for ts_from, ts_to, existing in self.iter_days(
            timestamp_from,
            timestamp_to,
            retry=retry,
        ):
            yield from self.iter_hours(ts_from, ts_to, existing)

    def iter_days(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: TradeDataRetry = False,
    ) -> Generator[tuple[datetime, datetime, list[datetime]], None, None]:
        """Yield each incomplete day with the minutes already covered."""
        if parse_datetime(timestamp_from) >= parse_datetime(timestamp_to):
            return
        timestamp_from = parse_datetime(timestamp_from).floor("min")
        timestamp_to = parse_datetime(timestamp_to).ceil("min")
        for ts_from, ts_to in iter_timeframe(
            timestamp_from, timestamp_to, value="1d", reverse=True
        ):
            existing = self.get_existing(
                ts_from,
                ts_to,
                retry=retry,
            )
            if not has_timestamps(ts_from, ts_to, existing):
                yield ts_from, ts_to, existing

    def iter_hours(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        partition_existing: list[datetime],
    ) -> Generator[tuple[datetime, datetime], None, None]:
        """Group consecutive missing minutes within each hour."""
        if parse_datetime(timestamp_from) >= parse_datetime(timestamp_to):
            return
        timestamp_from = parse_datetime(timestamp_from).floor("min")
        timestamp_to = parse_datetime(timestamp_to).ceil("min")
        for ts_from, ts_to in iter_timeframe(
            timestamp_from, timestamp_to, value="1h", reverse=True
        ):
            existing = [
                timestamp
                for timestamp in partition_existing
                if timestamp >= ts_from and timestamp < ts_to
            ]
            if not has_timestamps(ts_from, ts_to, existing):
                for start_time, end_time in iter_missing(
                    ts_from, ts_to, existing, reverse=True
                ):
                    max_ts_to = self.get_max_timestamp_to()
                    end = min(end_time, max_ts_to)
                    if start_time < end:
                        yield start_time, end

    def get_existing(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: TradeDataRetry = False,
    ) -> list[datetime]:
        """Return the minutes that should be skipped during this fetch.

        Ordinary collection keeps all stored coverage. A retry reopens failed
        partitions. RETRY_INDETERMINATE also reopens unverified ones. Discovery
        leaves the existing rows and files in place until a replacement arrives.
        """
        queryset = TradeData.objects.overlapping(
            self.symbol,
            timestamp_from,
            timestamp_to,
            (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
        )
        if retry:
            retry_indeterminate = retry == RETRY_INDETERMINATE
            if retry_indeterminate:
                queryset = queryset.filter(ok=True)
            else:
                queryset = queryset.exclude(ok=False)
        return get_existing(queryset.values("timestamp", "frequency"))
