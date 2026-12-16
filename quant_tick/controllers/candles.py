"""Aggregate one candle series from stored trades, one run at a time."""

import logging
import pickle
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from itertools import batched
from tempfile import SpooledTemporaryFile
from typing import TYPE_CHECKING, NamedTuple, assert_never

import pandas as pd

from quant_tick.constants import PartitionAction
from quant_tick.lib import parse_datetime
from quant_tick.lib.volume_brackets import parse_volume_brackets
from quant_tick.models.trades import TradeData

if TYPE_CHECKING:
    from quant_tick.models.candles import Candle, CandleCache

logger = logging.getLogger(__name__)


class AggregationConflict(RuntimeError):
    """A checkpoint or trade input changed before the candle write."""


class _Partition(NamedTuple):
    start: datetime
    end: datetime
    checkpoint: dict
    rows: list[dict]


class CandleAggregator:
    """One run owns the inputs read since the last commit and its calculation caches.

    Append commits each partition. Retry stages the same results before replacing
    the affected range in one transaction. Both recheck their inputs under lock.
    """

    def __init__(self, candle: "Candle"):
        self.candle = candle

    def run(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
        assert_lease_owned: Callable[[], None] | None = None,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> None:
        candle = self.candle
        parse_volume_brackets(candle.json_data.get("volume_brackets"))
        timestamp_from = parse_datetime(timestamp_from)
        timestamp_to = parse_datetime(timestamp_to)
        if any(ts != ts.floor("min") for ts in (timestamp_from, timestamp_to)):
            raise ValueError("Candle aggregation requires whole-minute boundaries.")
        if retry:
            # Window expansion and checkpoint rollback can turn an empty request
            # into a nonempty rebuild that discards later threshold candles.
            if timestamp_to <= timestamp_from:
                raise ValueError("timestamp_to must be after timestamp_from.")
            bounds = candle.clamp_timestamp_range(timestamp_from, timestamp_to)
            if bounds is None or bounds[0] >= bounds[1]:
                return
        self.assert_lease_owned = assert_lease_owned
        self.max_gap = max_gap
        with TradeData.storage_transaction(candle.symbol, assert_lease_owned):
            self.history_from = candle.get_history_from(timestamp_from, retry)
            self.revision = candle.cache_revision()
            self.watermark = (
                TradeData.objects.order_by("-pk").values_list("pk", flat=True).first()
                or 0
            )

        self.source_ids: set[int] = set()
        self.missing_history_through: datetime | None = None
        self.daily_target = None
        self.window_anchor: datetime | None = None
        self.restart: CandleCache | None = None
        self.resume_until: datetime | None = None

        timestamp_from, timestamp_to = candle.get_collection_range(
            timestamp_from, timestamp_to, retry, run=self
        )
        self.history_anchor = candle.get_history_anchor()
        start, end, checkpoint = candle.initialize(
            timestamp_from, timestamp_to, retry, max_gap=max_gap, run=self
        )
        if start >= end:
            return
        if retry:
            self.history_from = min(self.history_from, timestamp_from)
        self.history_from = candle.clamp_history_from(min(self.history_from, start))
        self.source_from = min(
            candle.get_source_timestamp_from(timestamp_from, {}),
            candle.get_source_timestamp_from(start, checkpoint),
        )
        if retry:
            partitions = self._partitions(start, end, checkpoint, retry=True)
            delete_replaced = candle.prepare_retry_deletion(
                start, end, checkpoint, anchor=self.window_anchor
            )
            self._retry(partitions, delete_replaced, timestamp_to)
        else:
            self._resume(start, end, checkpoint)

    def _resume(self, start, end, checkpoint):
        """Stop at retained fixed windows, then resume from the next saved state."""
        while start < end:
            stop = min(end, self.resume_until) if self.resume_until else end
            cursor = start
            for partition in self._partitions(start, stop, checkpoint, retry=False):
                self._append(partition)
                cursor = partition.end
                checkpoint = partition.checkpoint
            if stop == end or stop - cursor > self.max_gap:
                return
            if cursor < stop:
                self._finish_gap(cursor, stop, checkpoint)

            start, end, checkpoint = self.candle.initialize(
                stop, end, max_gap=self.max_gap, run=self
            )
            self.source_from = self.candle.get_source_timestamp_from(start, checkpoint)

    def _finish_gap(self, start, end, checkpoint):
        """A retained window can close an earlier candle across a tolerated gap."""
        rows, _ = self.candle.aggregate(start, end, pd.DataFrame(), checkpoint)
        with TradeData.storage_transaction(self.candle.symbol, self.assert_lease_owned):
            self._check_inputs(end)
            if rows:
                self.candle.write_data(start, end, rows)
            self.restart.delete()
            self.revision = self.candle.cache_revision()
        self.restart = None

    def _partitions(self, start, end, checkpoint, retry):
        """Consume each checkpoint before advancing the mutable running totals."""
        processed_until = start
        candle = self.candle
        trades = candle.iter_all(start, end, max_gap=self.max_gap, include_skipped=True)
        with closing(trades):
            for lower, upper, trade_data in trades:
                processed_until = upper
                self.source_ids.add(trade_data.pk)
                action = candle.get_partition_action(
                    lower, upper, max_gap=self.max_gap, run=self
                )
                match action:
                    case PartitionAction.SKIP:
                        if retry and candle.has_saved_output(lower, upper):
                            raise ValueError(
                                "Candle retry cannot aggregate a partition with unavailable warmup"
                            )
                        continue
                    case PartitionAction.CHECKPOINT:
                        rows = []
                    case PartitionAction.AGGREGATE:
                        rows, checkpoint = self._aggregate(
                            lower, upper, trade_data, checkpoint
                        )
                    case _:
                        assert_never(action)
                checkpoint["history_from"] = self.history_from
                yield _Partition(lower, upper, checkpoint, rows)
                logger.info("Candle %s: %s", candle, upper.replace(tzinfo=None))

        if retry and processed_until < end:
            raise ValueError(
                "Candle retry stopped before all requested trade partitions were read"
            )

    def _aggregate(self, start, end, trade_data, checkpoint):
        candle = self.candle
        summary = candle.get_trade_candle(
            start, end, trade_data, anchor=self.window_anchor
        )
        df = (
            pd.DataFrame()
            if summary is not None
            else candle.get_data_frame(start, end, trade_data)
        )
        pending, checkpoint = candle.get_incomplete_candle(start, [], checkpoint)
        checkpoint = candle.get_cache_data(start, checkpoint, run=self)
        rows, checkpoint = candle.aggregate(
            start, end, df, checkpoint, trade_candle=summary
        )
        return pending + rows, checkpoint

    def _append(self, partition):
        with TradeData.storage_transaction(self.candle.symbol, self.assert_lease_owned):
            self._check_inputs(partition.end)
            self._write(partition)
            self.revision = self.candle.cache_revision()
        self.source_from = partition.end
        self.source_ids.clear()
        self.missing_history_through = None

    def _retry(self, partitions, delete_replaced, requested_end):
        with SpooledTemporaryFile(max_size=1024 * 1024) as staged:
            count = 0
            for partition in partitions:
                pickle.dump(partition, staged)
                count += 1
            if not count:
                # A skipped warmup prepared no checkpoint to replace the saved history.
                return
            staged.seek(0)
            with TradeData.storage_transaction(
                self.candle.symbol, self.assert_lease_owned
            ):
                self._check_inputs(requested_end)
                delete_replaced()
                self.restart = None
                for _ in range(count):
                    self._write(pickle.load(staged))

    def _write(self, partition):
        start, end, checkpoint, rows = partition
        # A gap or skipped warmup can leave the restart outside the written slice.
        if self.restart is not None and self.restart.timestamp < start:
            self.restart.delete()
        self.candle.write_cache(start, end, checkpoint)
        self.candle.write_data(start, end, rows)
        self.restart = None
        if self.resume_until is not None and end < self.resume_until:
            # Advance the restart until later checkpoints are safe to resume.
            self.restart = self.candle.write_restart(end, checkpoint)

    def _check_inputs(self, end):
        self.candle.lock_for_write(self.revision)
        if self._sources_changed(end):
            raise AggregationConflict(
                "Trade source changed during aggregation; retry collection"
            )

    def _sources_changed(self, end):
        if (
            self.missing_history_through is not None
            and TradeData.objects.filter(
                symbol=self.candle.symbol,
                pk__gt=self.watermark,
                timestamp__lte=self.missing_history_through,
            ).exists()
        ):
            return True
        for ids in batched(self.source_ids, 1000):
            if TradeData.objects.filter(pk__in=ids).count() != len(ids):
                return True
        return (
            TradeData.objects.overlapping(
                self.candle.symbol, self.source_from, end, (1, 60, 1440)
            )
            .filter(pk__gt=self.watermark)
            .exists()
        )
