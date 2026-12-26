"""Prepare and atomically replace one hour or day of stored trade partitions."""

import logging
import warnings
from collections.abc import Callable
from datetime import datetime, timedelta

import pandas as pd
from django.db.models import QuerySet
from django.utils.translation import gettext_lazy as _

from quant_tick.constants import FileData, Frequency
from quant_tick.lib import is_decimal_close, merge_cache
from quant_tick.lib.candles import trade_partition_summary
from quant_tick.models import Symbol, TradeData
from quant_tick.models.task_state import close_old_task_connections
from quant_tick.services.trade_coverage import (
    source_snapshot,
    validate_compaction_frame,
)

logger = logging.getLogger(__name__)


class TradeCompactor:
    """Prepare files outside the transaction and recheck the originals under lock."""

    def __init__(
        self,
        symbol: Symbol,
        trade_data: QuerySet,
        assert_lease_owned: Callable[[], None] | None = None,
    ):
        self.symbol = symbol
        self.partitions = list(trade_data)
        self.snapshot = source_snapshot(self.partitions)
        self.assert_lease_owned = assert_lease_owned

    def run(self, start: datetime, end: datetime) -> None:
        frequency = int((end - start).total_seconds() / 60)
        assert frequency in (Frequency.HOUR, Frequency.DAY)
        if not self._covers_interval(start, end):
            logger.warning(
                "Skipping compaction for %s: sources no longer cover %s to %s",
                self.symbol,
                start,
                end,
            )
            return
        self.files = {}
        self.candle_frame = None
        if not self._prepare_files():
            return
        target = self._prepare_target(frequency)
        if target is None:
            return
        self._check_filenames(target)
        self._commit(target, start, end)
        logger.info(
            _("Converted {timestamp_from} {timestamp_to} to {frequency}").format(
                timestamp_from=start,
                timestamp_to=end,
                frequency="daily" if frequency == Frequency.DAY else "hourly",
            )
        )

    def _covers_interval(self, start, end):
        """The source query may have changed since the hour or day was selected."""
        cursor = start
        for row in self.partitions:
            if row.symbol_id != self.symbol.pk or row.timestamp != cursor:
                return False
            cursor += timedelta(minutes=row.frequency)
        return cursor == end

    def _prepare_files(self) -> bool:
        for field in TradeData.CANDLE_SOURCE_PRIORITY:
            if field not in self.symbol.trade_data_fields:
                continue
            frames = {
                row: row.get_data_frame(field)
                for row in self.partitions
                if getattr(row, field).name
            }
            if not frames:
                continue
            for row in self.partitions:
                try:
                    validate_compaction_frame(row, field, frames.get(row))
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    ArithmeticError,
                ) as exc:
                    logger.warning(
                        "Skipping compaction for %s at %s (%s, %d min). %s",
                        self.symbol,
                        row.timestamp.isoformat(),
                        field,
                        row.frequency,
                        exc,
                    )
                    return False
            df = self._combine_frames(field, frames)
            if len(df):
                self.files[field] = TradeData.prepare_data(df)
                if self.candle_frame is None:
                    self.candle_frame = df
        return True

    @staticmethod
    def _combine_frames(field, frames):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            df = pd.concat(frames.values())
        # Filtered groups leave ticks empty when no trade met the threshold.
        if "ticks" in df and "totalTicks" not in df:
            df["ticks"] = df.ticks.fillna(1)
        key = "totalNotional" if field == FileData.FILTERED else "notional"
        expected = sum(frame[key].sum() for frame in frames.values())
        assert is_decimal_close(expected, df[key].sum())
        df.reset_index(inplace=True)
        return df

    def _prepare_target(self, frequency) -> TradeData | None:
        first = self.partitions[0]
        target = TradeData(
            symbol=self.symbol,
            timestamp=first.timestamp,
            uid=first.uid,
            frequency=frequency,
            ok=self._validation_state(),
        )
        if self.candle_frame is not None:
            target.json_data = trade_partition_summary(
                self.candle_frame, compacted=True
            )
        elif not self._merge_summaries(target):
            return None
        return target

    def _merge_summaries(self, target) -> bool:
        candles = [
            dict(row.json_data["candle"])
            for row in self.partitions
            if row.json_data is not None and "candle" in row.json_data
        ]
        if not candles:
            target.json_data = None
            return True
        # Only verified quiet partitions can contribute zero to a partial summary.
        quiet = sum(row.ok is True and row.json_data is None for row in self.partitions)
        if len(candles) + quiet != len(self.partitions):
            logger.warning(
                "Preserving %s source partitions with incomplete trade summaries",
                self.symbol,
            )
            return False
        summary = candles[0]
        try:
            for candle in candles[1:]:
                summary = merge_cache(summary, candle)
        except ValueError:
            logger.warning("Preserving %s incompatible trade summaries", self.symbol)
            return False
        target.json_data = {"candle": summary}
        zero_ticks = sum(
            (row.json_data or {}).get("zero_ticks", 0) for row in self.partitions
        )
        if zero_ticks:
            target.json_data["zero_ticks"] = zero_ticks
        return True

    def _validation_state(self) -> bool | None:
        states = {row.ok for row in self.partitions}
        if False in states:
            return False
        return None if None in states else True

    def _check_filenames(self, target):
        target_names = {
            target._meta.get_field(str(field)).generate_filename(target, file.name)
            for field, file in self.files.items()
        }
        source_names = {
            getattr(row, field).name
            for row in self.partitions
            for field in FileData
            if getattr(row, field).name
        }
        if target_names & source_names:
            raise RuntimeError("Compacted target file conflicts with a source file.")

    def _commit(self, target, start, end):
        # Reading source files can leave the connection idle long enough to be dropped.
        close_old_task_connections()
        with TradeData.storage_transaction(self.symbol, self.assert_lease_owned):
            # Recheck the whole interval so newly overlapping rows are visible too.
            locked = list(
                TradeData.objects.select_for_update().overlapping(
                    self.symbol,
                    start,
                    end,
                    (Frequency.MINUTE, Frequency.HOUR, Frequency.DAY),
                )
            )
            if source_snapshot(locked) != self.snapshot:
                raise RuntimeError("TradeData changed during compaction.")
            if self.assert_lease_owned is not None:
                self.assert_lease_owned()

            target.save(force_insert=True)
            for field, file in self.files.items():
                getattr(target, field).save(file.name, file, save=False)
            if self.assert_lease_owned is not None:
                self.assert_lease_owned()
            if self.files:
                target.save(update_fields=[str(field) for field in self.files])
            for row in locked:
                row._skip_signal = True
                row.delete()
