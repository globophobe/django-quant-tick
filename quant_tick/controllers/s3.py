import datetime
import logging
import pickle
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby, pairwise
from operator import itemgetter
from tempfile import SpooledTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas import DataFrame

from quant_tick.constants import TradeDataRetry
from quant_tick.lib import (
    calculate_notional,
    calculate_tick_rule,
    filter_by_timestamp,
    get_current_time,
    get_min_time,
    gzip_downloader,
    set_dtypes,
)
from quant_tick.lib.download import ArchiveDownloadError
from quant_tick.models.symbols import Symbol
from quant_tick.models.trades import TradeData

from .base import BaseController
from .iterators import TradeDataIterator
from .rest import ExchangeREST

if TYPE_CHECKING:
    from quant_tick.services.trade_retries import DailyReplacement

logger = logging.getLogger(__name__)

NANOSECONDS_PER_HOUR = 3_600_000_000_000


def use_s3() -> datetime:
    date = get_current_time().date() - pd.Timedelta("2d")
    return datetime.datetime.combine(date, datetime.time.min).replace(
        tzinfo=datetime.UTC
    )


def get_archive_followup_start(timestamp_from: datetime.datetime) -> datetime.datetime:
    """Clamp the follow-up start to UTC midnight seven days ago at the earliest.

    A midnight cutoff keeps the first day intact for coverage checks. The
    archive pass and REST-only collectors retain the full requested range.
    """
    cutoff = get_min_time(get_current_time(), "1d") - datetime.timedelta(days=7)
    return max(timestamp_from, cutoff)


@dataclass
class ArchiveRetry:
    """Share one day's reference and archive between gaps and compacted repairs.

    Hours already checked by the planner stay out of ordinary gap collection,
    even when their reference was inconclusive. Only failed minutes need fills.
    """

    hours: frozenset[datetime.datetime]
    gaps: list[tuple[datetime.datetime, datetime.datetime]]
    candles: DataFrame
    minutes: set[datetime.datetime]
    frames: dict[datetime.datetime, DataFrame] | None = None

    @staticmethod
    def gap_windows(symbol, start, end, retry, hours):
        """Keep the iterator's newest-first order and whole-minute bounds."""
        return [
            (lower, upper)
            for lower, upper in TradeDataIterator(symbol).iter_all(start, end, retry)
            if get_min_time(lower, "1h") not in hours
        ]


def collect_archive_trades(
    symbol: Symbol,
    timestamp_from: datetime.datetime,
    timestamp_to: datetime.datetime,
    on_data_frame: Callable,
    *,
    archive: type["ChunkedExchangeS3"],
    followup: type[ExchangeREST],
    retry: TradeDataRetry = False,
    verbose: bool = False,
    staged: "DailyReplacement | None" = None,
    repairs: ArchiveRetry | None = None,
) -> None:
    """Collect archives over the requested range and revisit recent gaps.

    Unless retry is True, save verified WebSocket minutes before downloading
    archives so later passes can skip those minutes. On retries, check for
    missing reference candles before writing standalone archive windows.
    """
    options = {
        "timestamp_to": timestamp_to,
        "on_data_frame": on_data_frame,
        "retry": retry,
        "verbose": verbose,
    }
    if staged is not None:
        options["staged"] = staged.pending
    recent_start = get_archive_followup_start(timestamp_from)
    recent = None
    websocket_rows = None
    if recent_start < timestamp_to:
        recent = followup(symbol, timestamp_from=recent_start, **options)
        if repairs is not None:
            recent.skip_hours = repairs.hours
        if retry is not True:
            # Cleanup can remove these rows while the archive is downloading.
            websocket_rows = recent.get_websocket_rows(recent_start, timestamp_to)
            if repairs is None:
                recent.collect_websocket(websocket_rows=websocket_rows)
            elif recent.collect_websocket(
                websocket_rows=websocket_rows, candles=repairs.candles
            ):
                # Verified WebSocket minutes take precedence over the archive.
                repairs.gaps = repairs.gap_windows(
                    symbol, timestamp_from, timestamp_to, retry, repairs.hours
                )

    # Only a whole-day replacement stages every callback, including WebSocket.
    if staged is not None and staged.day is None:
        options.pop("staged")
    history = archive(symbol, timestamp_from=timestamp_from, **options)
    if retry and "staged" not in options:
        history.reference_reader = recent
        history.replacement = staged
    if repairs is None:
        history.main()
    else:
        history.collect_repairs(repairs)
    if recent is not None:
        recent.main(websocket_rows=websocket_rows)


class ExchangeS3(BaseController):
    """Base controller for daily exchange S3 archives."""

    archive_publication_grace_days = 7
    missing_archive_dates = frozenset()

    def get_url(self, date: datetime.date) -> str:
        raise NotImplementedError

    @property
    def gzipped_csv_columns(self) -> list:
        return [
            "timestamp",
            "symbol",
            "side",
            "size",
            "price",
            "tickDirection",
            "trdMatchID",
            "grossValue",
            "foreignNotional",
        ]

    @property
    def columns(self) -> list:
        return [
            "uid",
            "timestamp",
            "nanoseconds",
            "price",
            "volume",
            "notional",
            "tickRule",
        ]

    def main(self) -> None:
        """Write a whole day only when the entire day needs fetching."""
        iterator = TradeDataIterator(self.symbol)
        for timestamp_from, timestamp_to, existing in iterator.iter_days(
            self.timestamp_from,
            self.timestamp_to,
            retry=self.retry,
        ):
            date = timestamp_from.date()
            data_frame = self._load_archive(date, self.get_data_frame)
            if data_frame is not None:
                if data_frame.empty:
                    continue
                times = pd.to_datetime(data_frame.timestamp, utc=True)
                if (
                    times.isna().any()
                    or times.min().date() != date
                    or times.max().date() != date
                ):
                    raise ValueError(
                        f"Daily archive contains trades outside UTC date {date}"
                    )
                is_full_day = (
                    timestamp_from.time() == datetime.time.min
                    and timestamp_to == timestamp_from + pd.Timedelta("1d")
                )
                if existing or not is_full_day:
                    windows = iterator.iter_hours(
                        timestamp_from, timestamp_to, existing
                    )
                else:
                    windows = ((timestamp_from, timestamp_to),)
                for ts_from, ts_to in windows:
                    df = filter_by_timestamp(data_frame, ts_from, ts_to)
                    candles = self.get_candles(ts_from, ts_to)
                    self.on_data_frame(self.symbol, ts_from, ts_to, df, candles)
            elif self._should_stop_after_missing_archive(date):
                break

    def _load_archive(self, date: datetime.date, loader):
        """Leave recent unavailable archives for WebSocket/REST follow-up.

        Some public buckets return 403 for unpublished objects. Only tolerate
        that inside the publication grace window; an older 403 must not silently
        truncate backfill as though the exchange had no earlier history.
        """
        try:
            return loader(date)
        except ArchiveDownloadError as exc:
            today = get_current_time().date()
            cutoff = today - datetime.timedelta(
                days=self.archive_publication_grace_days
            )
            if exc.status_code != 403 or not cutoff <= date <= today:
                raise
            logger.info("Recent archive unavailable; leaving for follow-up: %s", exc)
            return None

    def _should_stop_after_missing_archive(self, date: datetime.date) -> bool:
        if date in self.missing_archive_dates:
            return False
        cutoff = get_current_time().date() - datetime.timedelta(
            days=self.archive_publication_grace_days
        )
        return date < cutoff

    def get_data_frame(self, date: datetime.date) -> DataFrame | None:
        """Download and parse one daily S3 file."""
        url = self.get_url(date)
        data_frame = gzip_downloader(url, self.gzipped_csv_columns)
        if data_frame is not None:
            df = self.filter_by_symbol(data_frame)
            if len(df):
                return self.parse_dtypes_and_strip_columns(df)
            return df

    def filter_by_symbol(self, data_frame: DataFrame) -> DataFrame:
        """Keep rows for the configured symbol."""
        if "symbol" in data_frame.columns:
            return data_frame[data_frame.symbol == self.symbol.api_symbol]
        else:
            return data_frame

    def parse_dtypes_and_strip_columns(self, data_frame: DataFrame) -> DataFrame:
        """Parse S3 columns into the canonical trade schema."""
        data_frame = set_dtypes(data_frame)
        data_frame = calculate_notional(data_frame)
        data_frame = calculate_tick_rule(data_frame)
        return data_frame[self.columns]


@dataclass
class _ArchiveOrder:
    """Equal timestamps leave the archive direction undecided across chunks."""

    allow_descending: bool
    last: int | None = None
    ascending: bool = False
    descending: bool = False

    def check(self, timestamps: np.ndarray) -> None:
        first = int(timestamps[0])
        previous = self.last if self.last is not None else first
        if first > previous or np.any(timestamps[1:] > timestamps[:-1]):
            self.ascending = True
        if first < previous or np.any(timestamps[1:] < timestamps[:-1]):
            self.descending = True
        if self.descending and (self.ascending or not self.allow_descending):
            raise ValueError("archive timestamps are not monotonic")
        self.last = int(timestamps[-1])


class ChunkedExchangeS3(ExchangeS3):
    """Combine archive chunks by UTC hour, checking order across chunk boundaries."""

    archive_chunksize = 200_000
    allow_descending_archive = False
    reference_reader: ExchangeREST | None = None
    replacement: "DailyReplacement | None" = None

    def get_data_frame_chunks(
        self,
        value: datetime.date,
    ) -> Iterable[DataFrame] | None:
        raise NotImplementedError

    def prepare_archive_chunk(self, data_frame: DataFrame) -> DataFrame:
        return data_frame

    def get_archive_timestamp_nanoseconds(
        self,
        data_frame: DataFrame,
    ) -> pd.Series:
        raise NotImplementedError

    def iter_archive_hours(
        self, data_frames: Iterable[DataFrame]
    ) -> Iterator[tuple[datetime.datetime, DataFrame]]:
        """Yield hours in archive order with chronological trades inside each hour."""
        order = _ArchiveOrder(allow_descending=self.allow_descending_archive)
        parts = self._iter_hour_parts(data_frames, order)
        for hour, group in groupby(parts, key=itemgetter(0)):
            timestamp = pd.Timestamp(hour, unit="h", tz="UTC").to_pydatetime()
            yield timestamp, self._combine_archive_hour(group, order)

    def _iter_hour_parts(
        self, data_frames: Iterable[DataFrame], order: _ArchiveOrder
    ) -> Iterator[tuple[int, DataFrame]]:
        for chunk in data_frames:
            frame = self.prepare_archive_chunk(chunk)
            if not len(frame):
                continue
            timestamps = self.get_archive_timestamp_nanoseconds(frame)
            values = timestamps.to_numpy(dtype="int64", copy=False)
            order.check(values)

            hours = values // NANOSECONDS_PER_HOUR
            boundaries = np.flatnonzero(hours[1:] != hours[:-1]) + 1
            for start, stop in pairwise((0, *boundaries, len(frame))):
                yield int(hours[start]), frame.iloc[start:stop]

    def _combine_archive_hour(
        self, group: Iterable[tuple[int, DataFrame]], order: _ArchiveOrder
    ) -> DataFrame:
        # A later chunk in this hour may be the first to establish direction.
        parts = [frame for _, frame in group]
        frame = (
            parts[0]
            if len(parts) == 1
            else pd.concat(parts, ignore_index=True, copy=False)
        )
        if order.descending and len(frame) > 1:
            timestamps = self.get_archive_timestamp_nanoseconds(frame)
            indices = np.argsort(
                timestamps.to_numpy(dtype="int64", copy=False),
                kind="stable",
            )
            frame = frame.iloc[indices].reset_index(drop=True)
        return frame

    def _dated_hours(self, chunks, date):
        for hour, raw in self.iter_archive_hours(chunks):
            if hour.date() != date:
                raise ValueError(
                    f"Daily archive contains trades outside UTC date {date}"
                )
            yield hour, raw

    def collect_repairs(self, repairs: ArchiveRetry) -> None:
        """Fill planned gaps and extract failed minutes in one archive pass."""
        if not repairs.gaps and not repairs.minutes:
            return
        date = self.timestamp_from.date()
        chunks = self._load_archive(date, self.get_data_frame_chunks)
        if chunks is not None:
            self._collect_day(
                chunks, repairs.gaps, self.timestamp_from, self.timestamp_to, repairs
            )

    def main(self) -> None:
        """Fetch daily archives and persist bounded hourly frames."""
        iterator = TradeDataIterator(self.symbol)
        for timestamp_from, timestamp_to, existing in iterator.iter_days(
            self.timestamp_from,
            self.timestamp_to,
            retry=self.retry,
        ):
            date = timestamp_from.date()
            chunks = self._load_archive(date, self.get_data_frame_chunks)
            if chunks is None:
                if self._should_stop_after_missing_archive(date):
                    break
                continue
            windows = iterator.iter_hours(timestamp_from, timestamp_to, existing)
            self._collect_day(chunks, windows, timestamp_from, timestamp_to)

    def _collect_day(self, chunks, windows, timestamp_from, timestamp_to, repairs=None):
        # A daily replacement already buffers encoded files. For other retries
        # defer callbacks until the last chunk and the reader's close succeed.
        defer = self.retry and self.staged is None
        date = timestamp_from.date()
        frames = {}
        repair_hours = (
            {get_min_time(at, "1h") for at in repairs.minutes} if repairs else set()
        )
        with SpooledTemporaryFile(max_size=1024 * 1024) as pending:
            count = 0
            saw_hour = False
            try:
                windows_by_hour = {}
                for start, end in sorted(windows):
                    hour = get_min_time(start, "1h")
                    windows_by_hour.setdefault(hour, []).append((start, end))
                # Capture coverage after verified WebSocket writes, and only
                # when an archive is available to compete with the REST pass.
                if self.replacement is not None:
                    self.replacement.begin_archive(timestamp_from, timestamp_to)
                candles = (
                    repairs.candles
                    if repairs
                    else self.get_candles(timestamp_from, timestamp_to)
                )
                for hour, raw_data in self._dated_hours(chunks, date):
                    saw_hour = True
                    hour_windows = windows_by_hour.pop(hour, ())
                    if not hour_windows and hour not in repair_hours:
                        del raw_data
                        continue
                    data_frame = self.parse_dtypes_and_strip_columns(raw_data)
                    if hour in repair_hours:
                        frames[hour] = data_frame.loc[
                            data_frame.timestamp.dt.floor("min").isin(repairs.minutes)
                        ]
                    for window_from, window_to in hour_windows:
                        trades = filter_by_timestamp(data_frame, window_from, window_to)
                        if defer:
                            pickle.dump((window_from, window_to, trades), pending)
                            count += 1
                        else:
                            self._write_archive_window(
                                window_from, window_to, trades, candles
                            )
                    del data_frame, raw_data
            finally:
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()

            if not saw_hour:
                return
            if repairs is not None:
                repairs.frames = frames
            pending.seek(0)
            for _ in range(count):
                self._write_archive_window(*pickle.load(pending), candles)
            empty = pd.DataFrame(columns=self.columns)
            for hour_windows in windows_by_hour.values():
                for window_from, window_to in hour_windows:
                    self._write_archive_window(
                        window_from,
                        window_to,
                        empty,
                        candles,
                    )

    def _write_archive_window(
        self,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        trades: DataFrame,
        candles: DataFrame,
    ) -> None:
        window_candles = filter_by_timestamp(
            candles,
            timestamp_from,
            timestamp_to,
        )
        # The daily candle response may omit minutes present in the archive.
        reader = self.reference_reader
        if (
            reader is not None
            and timestamp_from >= reader.timestamp_from
            and not TradeData.reference_covers(
                self.symbol, timestamp_from, timestamp_to, window_candles
            )
        ):
            fresh = reader.get_candles(timestamp_from, timestamp_to)
            if TradeData.reference_covers(
                self.symbol, timestamp_from, timestamp_to, fresh
            ):
                window_candles = fresh
        self.on_data_frame(
            self.symbol,
            timestamp_from,
            timestamp_to,
            trades,
            window_candles,
        )
