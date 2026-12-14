import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd
from django.db.models import Exists, OuterRef, Q
from pandas import DataFrame

from quant_tick.constants import Frequency
from quant_tick.lib import (
    assert_type_decimal,
    filter_by_timestamp,
    get_current_time,
    get_existing,
    get_min_time,
    has_zero_trade_candle,
    iter_missing,
    iter_window,
)
from quant_tick.lib.trade_partition import TradePartition
from quant_tick.models.trades import TradeData
from quant_tick.models.websocket import WebSocketData

from .base import BaseController
from .iterators import TradeDataIterator

logger = logging.getLogger(__name__)
# Bound quiet-window candle requests; retained rows remain eligible at any age.
WEBSOCKET_DATA_LOOKBACK = pd.Timedelta("1h")
WEBSOCKET_REST_BACKFILL_MAX_INVALID_RANGES = 2


def is_terminal_page(
    data: list,
    *,
    get_timestamp: Callable,
    interval: timedelta,
    max_results: int,
) -> bool:
    """A short page can still span a full window when intervals are missing."""
    if len(data) >= max_results:
        return False
    timestamps = [get_timestamp(item) for item in data]
    if not timestamps:
        return True
    expected_span = interval * (max_results - 1)
    return max(timestamps) - min(timestamps) < expected_span


def iter_api(
    url: str,
    get_api_pagination_id: Callable,
    get_api_timestamp: Callable,
    get_api_response: Callable,
    max_results: int,
    min_elapsed_per_request: int,
    timestamp_from: datetime | None = None,
    pagination_id: str | None = None,
    log_format: str | None = None,
    is_terminal_page: Callable[[list], bool] | None = None,
) -> list:
    """Return the rows, whether the API is exhausted, and the next cursor.

    A full page ending at timestamp_from may leave more trades at that
    same instant. The trade paginator follows the returned cursor.
    """
    results = []
    last_data = []
    seen_cursors = set()
    stop_iteration = False
    while not stop_iteration:
        start = time.time()
        data = get_api_response(
            url, timestamp_from=timestamp_from, pagination_id=pagination_id
        )
        if not isinstance(data, list):
            raise TypeError("REST page must be a list")
        if not data:
            is_last_iteration = stop_iteration = True
        else:
            last_trade = data[-1]
            timestamp = get_api_timestamp(last_trade)
            pagination_id = get_api_pagination_id(
                timestamp, last_data=last_data, data=data
            )
            is_terminal = (
                is_terminal_page(data)
                if is_terminal_page is not None
                else len(data) < max_results
            )
            is_last_iteration = pagination_id is None or is_terminal
            # Inclusive pages can share a trade, but must lead to a new cursor.
            if not is_last_iteration:
                if pagination_id in seen_cursors:
                    raise ValueError("REST pagination cursor did not advance")
                seen_cursors.add(pagination_id)
            last_data = data
            results.extend(data)
            is_within_partition = timestamp_from and timestamp > timestamp_from
            if is_last_iteration or not is_within_partition:
                stop_iteration = True
            if log_format and timestamp:
                t = timestamp.replace(tzinfo=None).isoformat()
                if not timestamp.microsecond:
                    t += ".000000"
                logger.info(log_format.format(timestamp=t))
        elapsed = time.time() - start
        if elapsed < min_elapsed_per_request:
            time.sleep(min_elapsed_per_request - elapsed)
    return results, is_last_iteration, pagination_id


def get_api_max_requests_reset(seconds: int) -> float:
    return time.time() + seconds


def set_api_environ_vars(
    max_requests_reset_key: str,
    total_requests_key: str,
    max_requests_reset: float,
    reset: bool = False,
) -> None:
    if reset or (max_requests_reset_key not in os.environ):
        max_requests_reset = get_api_max_requests_reset(max_requests_reset)
        os.environ[max_requests_reset_key] = str(max_requests_reset)
    if reset or (total_requests_key not in os.environ):
        os.environ[total_requests_key] = str(0)


def increment_api_total_requests(total_requests_key: str) -> None:
    total_requests = int(os.environ[total_requests_key])
    os.environ[total_requests_key] = str(total_requests + 1)


def throttle_api_requests(
    max_requests_reset_key: str,
    total_requests_key: str,
    max_requests_reset: float,
    max_requests: int,
) -> None:
    """Throttle requests using env-backed request counters."""
    set_api_environ_vars(
        max_requests_reset_key,
        total_requests_key,
        max_requests_reset,
        reset=False,
    )
    now = time.time()
    value = float(os.environ[max_requests_reset_key])
    if now >= value:
        set_api_environ_vars(
            max_requests_reset_key,
            total_requests_key,
            max_requests_reset,
            reset=True,
        )
    else:
        total_requests = int(os.environ[total_requests_key])
        if total_requests >= max_requests:
            sleep_time = float(os.environ[max_requests_reset_key]) - now
            if sleep_time > 0:
                logger.info(f"Max requests, sleeping {sleep_time} seconds")
                time.sleep(sleep_time)
            # Count the admitted request in the new window, not the expired one.
            set_api_environ_vars(
                max_requests_reset_key,
                total_requests_key,
                max_requests_reset,
                reset=True,
            )


@dataclass
class TradeFrames:
    """Collect enabled representations in source order for one partition write."""

    raw: list[DataFrame] = field(default_factory=list)
    aggregated: list[DataFrame] = field(default_factory=list)
    filtered: list[DataFrame] = field(default_factory=list)

    def append(self, partition: TradePartition) -> None:
        if partition.raw is not None:
            self.raw.append(partition.raw)
        if partition.aggregated is not None:
            self.aggregated.append(partition.aggregated)
        if partition.filtered is not None:
            self.filtered.append(partition.filtered)

    def combine(self) -> TradePartition:
        def concat(frames):
            return pd.concat(frames, ignore_index=True) if frames else None

        return TradePartition(
            raw=concat(self.raw),
            aggregated=concat(self.aggregated),
            filtered=concat(self.filtered),
        )

    def add_websocket_minutes(
        self, partitions: dict[datetime, TradePartition], start: datetime, end: datetime
    ) -> None:
        # Outside the repair span, only confirmed quiet minutes can be absent.
        for minute, _ in iter_window(start, end, value="1min"):
            if minute in partitions:
                self.append(partitions[minute])


class TradePaginator:
    """Walk REST history backwards, carrying older trades into adjacent windows."""

    def __init__(self, controller: "ExchangeREST") -> None:
        self.controller = controller
        self.reset()

    def reset(self) -> None:
        self._buffer: list[dict] = []
        self._pagination_id = None
        self._last_page = False
        self._next_end = None

    @property
    def exhausted(self) -> bool:
        return self._last_page and not self._buffer

    def fetch(self, start: datetime, end: datetime) -> DataFrame:
        if self._next_end is not None and end != self._next_end:
            self.reset()
        if self._pagination_id is None:
            self._pagination_id = self.controller.get_pagination_id(end)

        self._fetch_until(start)
        trades, self._buffer = self.controller.split_trades(start, end, self._buffer)
        self._next_end = start

        frame = self.controller.get_data_frame(trades)
        if len(frame):
            self.controller.assert_data_frame(start, end, frame, trades)
        return frame

    def _fetch_until(self, start: datetime) -> None:
        while not self._last_page:
            oldest = self.controller.get_oldest_timestamp(self._buffer)
            # Trades at the inclusive start can span several pages.
            if oldest is not None and oldest < start:
                break
            data, self._last_page, next_id = self.controller.iter_api(
                start, self._pagination_id
            )
            if not self._last_page and next_id == self._pagination_id:
                raise ValueError("REST pagination cursor did not advance")
            self._pagination_id = next_id
            self._buffer.extend(self.controller.parse_data(data))


class ExchangeREST(BaseController):
    """Base controller for REST trade ingestion.

    Capture enabled WebSocket payloads outside validated stored coverage before
    network requests, then refresh each window after fetching its candles.
    Cleanup cannot remove captured evidence, and late arrivals can complete a
    minute before validation. Archive callers may pass a snapshot taken before
    their own requests. Normal collection and indeterminate repairs prefer
    validated WebSocket minutes; explicit REST retries bypass them.
    """

    partition_scoped = False
    skip_hours: frozenset[datetime] = frozenset()

    def get_pagination_id(self, timestamp_to: datetime):
        raise NotImplementedError

    def iter_api(
        self, timestamp_from: datetime, pagination_id
    ) -> tuple[list, bool, object]:
        raise NotImplementedError

    def get_max_timestamp_to(self) -> datetime:
        """Get the latest safe timestamp_to for exchange data."""

    def get_timestamp_to(
        self, timestamp_to: datetime, max_timestamp_to: datetime
    ) -> datetime:
        """Clamp timestamp_to to complete exchange data."""

    def is_history_exhausted(self, timestamp_to: datetime) -> bool:
        """Confirm that no trades remain before an empty backfill slice."""
        return False

    def iter_candle_windows(self):
        for start, end in TradeDataIterator(self.symbol).iter_all(
            self.timestamp_from, self.timestamp_to, retry=self.retry
        ):
            if self.skip_hours and get_min_time(start, "1h") in self.skip_hours:
                continue
            if not self.staged:
                yield start, end, self.get_candles(start, end)
                continue
            # A single fetch can span several independent minute partitions.
            # Recheck all of them against one reference before fetching trades.
            rows = [
                self.staged[at]
                for at, _ in iter_window(start, end)
                if at in self.staged
            ]
            verified = sum(row.frequency for row in rows if row.ok is True)
            if timedelta(minutes=verified) == end - start:
                continue
            candles = self.get_candles(start, end)
            for row in rows:
                if row.ok is not True:
                    row.revalidate_staged(candles)
            covered = get_existing(
                [
                    {"timestamp": row.timestamp, "frequency": row.frequency}
                    for row in rows
                    if row.ok is True
                ]
            )
            for lower, upper in iter_missing(start, end, covered, reverse=True):
                yield lower, upper, filter_by_timestamp(candles, lower, upper)

    def main(self, *, websocket_rows=None) -> None:
        """Collect newest first. Only ordinary backfills probe for older history."""
        if self.retry is not True and websocket_rows is None:
            websocket_rows = self.get_websocket_rows(
                self.timestamp_from, self.timestamp_to
            )
        lookback_start = self.get_websocket_timestamp_from()
        paginator = TradePaginator(self)
        for start, end, candles in self.iter_candle_windows():
            if self._collect_websocket_window(
                start, end, candles, websocket_rows, lookback_start
            ):
                paginator.reset()
                continue

            if self.partition_scoped:
                frame = self.on_rest_data_frame(start, end, candles)
                if not self.retry and frame.empty and self.is_history_exhausted(start):
                    break
                continue

            frame = paginator.fetch(start, end)
            self.on_data_frame(self.symbol, start, end, frame, candles)
            if paginator.exhausted:
                break

    def _collect_websocket_window(
        self, start, end, candles, websocket_rows, lookback_start
    ) -> bool:
        if self.retry is True:
            return False

        partitions = self.validate_websocket_partitions(
            start, end, candles, websocket_rows=websocket_rows
        )
        recent_start = max(start, lookback_start)
        quiet = recent_start < end and self.has_zero_trade_candles(
            candles, recent_start, end
        )
        if not partitions and not quiet:
            return False

        self.on_websocket_partitions(
            start, end, candles, partitions, websocket_timestamp_from=lookback_start
        )
        return True

    def get_websocket_rows(self, timestamp_from, timestamp_to):
        covered = TradeData.objects.overlapping(
            self.symbol,
            OuterRef("timestamp"),
            OuterRef("timestamp") + timedelta(minutes=1),
            (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
        )
        if self.retry:
            covered = covered.filter(ok=True)
        fields = ["timestamp"]
        if self.symbol.save_raw:
            fields.append("raw_trades")
        if self.symbol.save_aggregated:
            fields.append("aggregated_trades")
        if self.symbol.significant_trade_filter:
            fields.append("filtered_trades")
        return {
            row.timestamp: row
            for row in (
                WebSocketData.objects.for_symbol(self.symbol)
                .filter(timestamp__gte=timestamp_from, timestamp__lt=timestamp_to)
                .filter(~Exists(covered))
                .only(*fields)
            )
        }

    def collect_websocket(
        self, *, websocket_rows=None, validated_only=True, candles=None
    ) -> bool:
        """Return whether the caller needs to refresh its planned gap coverage."""
        if self.retry is True:
            return False
        # An archive follow-up may still have a snapshot of a minute that was
        # missing at collection start. Only verified data may improve that write.
        captured = set(websocket_rows or ()) if not validated_only else set()
        if websocket_rows is None:
            websocket_rows = self.get_websocket_rows(
                self.timestamp_from, self.timestamp_to
            )
        timestamp_from = self._websocket_start(
            self.timestamp_from, self.timestamp_to, websocket_rows
        )
        timestamp_to = self.timestamp_to
        if timestamp_from >= timestamp_to:
            return False

        stored = TradeData.objects.overlapping(
            self.symbol,
            timestamp_from,
            timestamp_to,
            (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
        )
        reopen = Q(frequency=Frequency.MINUTE) & ~Q(ok=True)
        if not self.retry:
            reopen &= Q(timestamp__in=captured)
        stored = stored.exclude(reopen)
        covered = set(get_existing(stored.values("timestamp", "frequency")))
        pending = [
            (start, end)
            for start, end in iter_window(
                timestamp_from, timestamp_to, value="1min", reverse=True
            )
            if start not in covered
        ]
        if not pending:
            return False
        timestamp_from, timestamp_to = pending[-1][0], pending[0][1]
        if candles is None or not TradeData.reference_covers(
            self.symbol, timestamp_from, timestamp_to, candles
        ):
            candles = self.get_candles(timestamp_from, timestamp_to)
        else:
            candles = filter_by_timestamp(candles, timestamp_from, timestamp_to)
        partitions = self.validate_websocket_partitions(
            timestamp_from,
            timestamp_to,
            candles,
            websocket_rows=websocket_rows,
            validated_only=validated_only,
        )
        for ts_from, ts_to in pending:
            # Recheck coverage after fetching candles, including new compactions.
            current = list(
                TradeData.objects.overlapping(
                    self.symbol,
                    ts_from,
                    ts_to,
                    (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
                ).values_list("frequency", "ok")
            )
            if any(freq != Frequency.MINUTE or ok is True for freq, ok in current):
                continue
            frames = partitions.get(ts_from)
            if current and not self.retry:
                if ts_from not in captured or frames is None:
                    continue
                if (
                    TradeData.validate(
                        self.symbol, ts_from, ts_to, candles, **frames.as_kwargs()
                    )
                    is not True
                ):
                    continue
            if frames is None:
                if not has_zero_trade_candle(
                    self.symbol.exchange,
                    candles,
                    ts_from,
                    ts_to,
                ):
                    continue
                self.on_data_frame(
                    self.symbol,
                    ts_from,
                    ts_to,
                    pd.DataFrame([]),
                    candles,
                )
                continue

            self._on_trade_frames(ts_from, ts_to, candles, frames)
        return True

    def _on_trade_frames(self, start, end, candles, partition: TradePartition):
        self.on_data_frame(
            self.symbol,
            start,
            end,
            partition.validation_frame,
            candles,
            **partition.as_kwargs(),
        )

    def validate_websocket_partitions(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        candles: DataFrame,
        *,
        websocket_rows=None,
        validated_only=True,
    ) -> dict[datetime, TradePartition]:
        if websocket_rows is None:
            websocket_rows = {}
        websocket_rows.update(self.get_websocket_rows(timestamp_from, timestamp_to))
        partitions = {}
        for minute, row in websocket_rows.items():
            bucket_to = minute + pd.Timedelta("1min")
            if minute < timestamp_from or bucket_to > timestamp_to:
                continue
            frames = self.validate_websocket_partition(
                row, bucket_to, candles, validated_only=validated_only
            )
            if frames is not None:
                partitions[minute] = frames
        return partitions

    @staticmethod
    def get_websocket_timestamp_from() -> datetime:
        return get_min_time(get_current_time() - WEBSOCKET_DATA_LOOKBACK, "1min")

    def _websocket_start(self, start, end, minutes, lookback_start=None):
        """Earlier retained minutes extend the normal WebSocket lookback."""
        if lookback_start is None:
            lookback_start = self.get_websocket_timestamp_from()
        first_available = min(minutes, default=end)
        return max(start, min(lookback_start, first_available))

    def validate_websocket_partition(
        self,
        row: WebSocketData,
        timestamp_to: datetime,
        candles: DataFrame,
        *,
        validated_only=True,
    ) -> TradePartition | None:
        trades = row.get_data_frames(self.symbol)
        if not trades.has_frames:
            return None
        try:
            prepared, ok = TradeData.prepare_and_validate(
                self.symbol, row.timestamp, timestamp_to, candles, trades
            )
            # A derived aggregate can replace an omitted aggregate. An
            # aggregate-only payload cannot supply raw fills, even on fallback.
            enabled = prepared.enabled_for(self.symbol)
            supplied = sum(frame is not None and not frame.empty for frame in enabled)
            if supplied != len(self.symbol.trade_data_fields):
                return None
            if validated_only and ok is not True:
                return None
        except Exception:
            logger.exception("%s: websocket data validation failed", self.symbol)
            return None
        logger.info(
            "%s: websocket data validation ok=%s timestamp=%s",
            self.symbol,
            ok,
            row.timestamp.isoformat(),
        )
        return enabled

    def on_websocket_partitions(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        candles: DataFrame,
        websocket_partitions: dict[datetime, TradePartition],
        *,
        websocket_timestamp_from: datetime | None = None,
    ) -> None:
        websocket_start = self._websocket_start(
            timestamp_from, timestamp_to, websocket_partitions, websocket_timestamp_from
        )
        gaps = self.get_invalid_websocket_ranges(
            websocket_start, timestamp_to, websocket_partitions, candles
        )
        if self.should_fetch_rest_only_for_websocket_ranges(gaps):
            self.on_rest_data_frame(timestamp_from, timestamp_to, candles)
            return

        frames = TradeFrames()
        if timestamp_from < websocket_start:
            frames.append(self._fetch_rest_frames(timestamp_from, websocket_start))
        if gaps:
            # One REST span preserves provider ordering even between separate gaps.
            repair_start, repair_end = gaps[0][0], gaps[-1][1]
            frames.add_websocket_minutes(
                websocket_partitions, websocket_start, repair_start
            )
            frames.append(self._fetch_rest_frames(repair_start, repair_end))
            websocket_start = repair_end
        frames.add_websocket_minutes(
            websocket_partitions, websocket_start, timestamp_to
        )
        self._on_trade_frames(timestamp_from, timestamp_to, candles, frames.combine())

    def _rest_partition(self, start, end) -> TradePartition:
        return TradePartition(raw=self.fetch_rest_data_frame(start, end))

    def _fetch_rest_frames(self, start, end) -> TradePartition:
        prepared = self._rest_partition(start, end).prepare(self.symbol, start, end)
        return prepared.enabled_for(self.symbol)

    def get_invalid_websocket_ranges(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        websocket_partitions: dict[datetime, TradePartition],
        candles: DataFrame,
    ) -> list[tuple[datetime, datetime]]:
        ranges = []
        for start, end in iter_window(timestamp_from, timestamp_to, value="1min"):
            if start in websocket_partitions or has_zero_trade_candle(
                self.symbol.exchange, candles, start, end
            ):
                continue
            if ranges and ranges[-1][1] == start:
                ranges[-1] = ranges[-1][0], end
            else:
                ranges.append((start, end))
        return ranges

    def has_zero_trade_candles(
        self,
        candles: DataFrame,
        timestamp_from: datetime,
        timestamp_to: datetime,
    ) -> bool:
        for ts_from, ts_to in iter_window(timestamp_from, timestamp_to, value="1min"):
            if not has_zero_trade_candle(
                self.symbol.exchange,
                candles,
                ts_from,
                ts_to,
            ):
                return False
        return True

    @staticmethod
    def should_fetch_rest_only_for_websocket_ranges(
        invalid_ranges: list[tuple[datetime, datetime]],
    ) -> bool:
        return len(invalid_ranges) > WEBSOCKET_REST_BACKFILL_MAX_INVALID_RANGES

    def on_rest_data_frame(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        candles: DataFrame,
    ) -> DataFrame:
        data_frame = self.fetch_rest_data_frame(timestamp_from, timestamp_to)
        self.on_data_frame(
            self.symbol,
            timestamp_from,
            timestamp_to,
            data_frame,
            candles,
        )
        return data_frame

    def fetch_rest_data_frame(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
    ) -> DataFrame:
        return TradePaginator(self).fetch(timestamp_from, timestamp_to)

    def retry_partitions(self, start, end, candles) -> list[TradePartition] | None:
        """Prepare a failed range without writing. None means history is unavailable."""
        return [self._rest_partition(start, end).prepare(self.symbol, start, end)]

    def retry_minutes(self, minutes, candles):
        """Request consecutive failed minutes together from time-based readers."""
        result = []
        for start, end in iter_missing(
            self.timestamp_from, self.timestamp_to, [], timestamps=minutes
        ):
            parts = self.retry_partitions(start, end, candles)
            if parts is None:
                return None
            result.extend(parts)
        return result

    def get_oldest_timestamp(self, trades: list[dict]) -> datetime | None:
        if trades:
            return trades[-1]["timestamp"]
        return None

    def split_trades(
        self, timestamp_from: datetime, timestamp_to: datetime, trades: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        """Keep the first occurrence of each trade ID and buffer older trades."""
        unique = set()
        valid_trades = []
        buffered_trades = []
        for trade in trades:
            uid = trade["uid"]
            if uid in unique:
                continue
            unique.add(uid)
            timestamp = trade["timestamp"]
            if timestamp_from <= timestamp < timestamp_to:
                valid_trades.append(trade)
            elif timestamp < timestamp_from:
                buffered_trades.append(trade)
        return valid_trades, buffered_trades

    def parse_data(self, data: list) -> list:
        raise NotImplementedError

    def get_data_frame(self, trades: list) -> DataFrame:
        """Reverse the newest-first REST response for chronological aggregation."""
        data_frame = pd.DataFrame(trades, columns=self.columns)
        return data_frame.iloc[::-1]

    def assert_data_frame(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data_frame: DataFrame,
        trades: list | None = None,
    ) -> None:
        """Check trade IDs, decimal amounts and the time span of multirow frames."""
        assert len(data_frame["uid"].unique()) == len(trades)
        assert_type_decimal(data_frame, ("price", "volume", "notional"))
        df = data_frame.sort_values(["timestamp", "nanoseconds", "index"])
        if len(df) >= 2:
            assert (
                timestamp_from
                <= df.iloc[0].timestamp
                <= df.iloc[-1].timestamp
                < timestamp_to
            )


class ExchangeWebSocket(ExchangeREST):
    """Recover missing or unvalidated minutes outside compacted partitions."""

    def main(self, *, websocket_rows=None) -> None:
        self.collect_websocket(websocket_rows=websocket_rows, validated_only=False)


class IntegerPaginationMixin:
    """Resume backward pagination from the next stored trade ID."""

    def get_pagination_id(self, timestamp_from: datetime) -> int | None:
        if self.staged:
            for at, row in sorted(self.staged.items()):
                if at >= timestamp_from and row.ok is True and row.uid != "":
                    return row.uid
        return TradeData.objects.get_last_uid(self.symbol, timestamp_from)

    def retry_minutes(self, minutes, candles):
        """Walk the ID range once, keeping only requested minutes before derivation."""
        if self.partition_scoped:
            return super().retry_minutes(minutes, candles)
        start, end = min(minutes), max(minutes) + timedelta(minutes=1)
        frames = self._rest_partition(start, end)
        selected = TradePartition(
            *(
                frame.loc[frame.timestamp.dt.floor("min").isin(minutes)]
                if frame is not None and len(frame)
                else frame
                for frame in frames
            )
        )
        return [selected.prepare(self.symbol, start, end)]


class SequentialIntegerMixin(IntegerPaginationMixin):
    """Walk backwards through forward pages of sequential trade IDs."""

    first_trade_id: int
    trade_page_size: int

    def get_pagination_id(self, timestamp_to: datetime) -> int | None:
        next_id = super().get_pagination_id(timestamp_to)
        if next_id is None:
            return None
        # Inclusive fromId reads forward. Starting at next_id can return a
        # short final page containing only trades after the requested window.
        return max(self.first_trade_id, int(next_id) - self.trade_page_size)

    def assert_data_frame(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data_frame: DataFrame,
        trades: list | None = None,
    ) -> None:
        """Check that the ID span matches the trade count in either direction."""
        super().assert_data_frame(timestamp_from, timestamp_to, data_frame, trades)
        expected = len(trades) - 1
        diff = data_frame["index"].diff().dropna()
        assert abs(diff.sum()) == expected
