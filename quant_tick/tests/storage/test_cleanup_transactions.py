from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Event
from unittest.mock import patch

import pandas as pd
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.db import OperationalError, connections, transaction

from quant_tick import storage as trade_storage
from quant_tick.constants import FileData, Frequency
from quant_tick.models import TradeData
from quant_tick.storage import (
    clean_trade_data_overlaps,
    clean_unlinked_trade_data_files,
)

from .base import TradeStorageTransactionTestCase


class CleanupTransactionTest(TradeStorageTransactionTestCase):
    def test_failed_file_deletion_is_recoverable_without_database_rows(self):
        for failure_count in (1, 2):
            with self.subTest(failure_count=failure_count):
                symbol = self.get_symbol(save_raw=True, save_aggregated=True)
                start, end = (
                    self.timestamp_from - pd.Timedelta("1h"),
                    self.timestamp_from,
                )
                raw = pd.DataFrame(
                    [self.get_random_trade(timestamp=start, notional=Decimal(1))]
                )
                row = TradeData.write(
                    symbol,
                    start,
                    end,
                    raw[["timestamp", "notional"]].set_index("timestamp"),
                    raw_trades=raw,
                )[0]
                self.assertTrue(row.ok)
                storage = row.raw_data.storage
                storage.delete(row.raw_data.name)
                name = row.aggregated_data.name
                boundary_raw = raw.assign(timestamp=end)
                boundary = TradeData.write(
                    symbol,
                    end,
                    end + pd.Timedelta("1min"),
                    boundary_raw[["timestamp", "notional"]].set_index("timestamp"),
                    raw_trades=boundary_raw,
                )[0]
                storage.delete(boundary.raw_data.name)
                outside = TradeData(
                    symbol=symbol,
                    timestamp=start + pd.Timedelta("1d"),
                    frequency=Frequency.HOUR,
                )
                outside.raw_data.save(
                    "outside.parquet", ContentFile(b"outside requested day"), save=False
                )
                delete = storage.delete
                failures = []

                def fail_delete(
                    path,
                    target=name,
                    attempts=failures,
                    limit=failure_count,
                    remove=delete,
                ):
                    if str(path) == target and len(attempts) < limit:
                        attempts.append(path)
                        raise OSError("temporary deletion failure")
                    return remove(path)

                args = (
                    "clean_trade_data",
                    "--code-name",
                    symbol.code_name,
                    "--date-from",
                    start.strftime("%Y-%m-%d"),
                    "--time-from",
                    start.strftime("%H:%M"),
                    "--date-to",
                    end.strftime("%Y-%m-%d"),
                    "--time-to",
                    end.strftime("%H:%M"),
                )
                with (
                    patch.object(storage, "delete", side_effect=fail_delete),
                    self.assertLogs("django.db.backends.base", "ERROR"),
                ):
                    if failure_count == 2:
                        with self.assertRaisesRegex(OSError, "temporary deletion"):
                            call_command(*args)
                    else:
                        call_command(*args)
                self.assertFalse(TradeData.objects.filter(pk=row.pk).exists())
                self.assertTrue(TradeData.objects.filter(pk=boundary.pk).exists())
                self.assertFalse(boundary.get_data_frame(FileData.AGGREGATED).empty)
                symbol.save_aggregated = False
                symbol.save(update_fields=["save_aggregated"])
                call_command(*args)
                self.assertFalse(storage.exists(name))
                self.assertTrue(storage.exists(outside.raw_data.name))
                self.assertTrue(TradeData.objects.filter(pk=boundary.pk).exists())
                self.assertFalse(boundary.get_data_frame(FileData.AGGREGATED).empty)

    def test_missing_file_cleanup_preserves_surviving_files_until_commit(self):
        for rollback in (False, True):
            with self.subTest(rollback=rollback):
                symbol = self.get_symbol(
                    save_raw=True, save_aggregated=True, significant_trade_filter=1
                )
                start = self.timestamp_from
                end = start + pd.Timedelta("1h")
                raw = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start, price=Decimal(100), notional=Decimal(1)
                        )
                    ]
                )
                candles = raw[["timestamp", "notional"]].set_index("timestamp")
                original = TradeData.write(symbol, start, end, candles, raw_trades=raw)[
                    0
                ]
                self.assertTrue(original.ok)
                original.raw_data.storage.delete(original.raw_data.name)
                surviving = (FileData.AGGREGATED, FileData.FILTERED)
                for field in surviving:
                    self.assertFalse(original.get_data_frame(field).empty)
                with transaction.atomic():
                    call_command(
                        "clean_trade_data",
                        "--code-name",
                        symbol.code_name,
                        "--date-from",
                        start.strftime("%Y-%m-%d"),
                        "--time-from",
                        start.strftime("%H:%M"),
                        "--date-to",
                        end.strftime("%Y-%m-%d"),
                        "--time-to",
                        end.strftime("%H:%M"),
                    )
                    self.assertFalse(TradeData.objects.filter(pk=original.pk).exists())
                    for field in surviving:
                        stored = getattr(original, field)
                        self.assertTrue(stored.storage.exists(stored.name))
                        self.assertFalse(original.get_data_frame(field).empty)
                    if rollback:
                        transaction.set_rollback(True)
                self.assertEqual(
                    TradeData.objects.filter(pk=original.pk).exists(), rollback
                )
                if rollback:
                    restored = TradeData.objects.get(pk=original.pk)
                    self.assertTrue(restored.ok)
                    for field in surviving:
                        self.assertFalse(restored.get_data_frame(field).empty)
                else:
                    for field in surviving:
                        deleted = getattr(original, field)
                        self.assertFalse(deleted.storage.exists(deleted.name))

    def test_overlap_cleanup_rechecks_covering_row_after_complete_replacement(self):
        for covering, frequency, count in (
            (Frequency.HOUR, Frequency.MINUTE, 60),
            (Frequency.DAY, Frequency.HOUR, 24),
        ):
            with self.subTest(covering=covering):
                self.check_covering_replacement(covering, frequency, count)

    def check_covering_replacement(self, covering, frequency, count):
        symbol = self.get_symbol()
        start = self.timestamp_from
        end = start + pd.Timedelta(minutes=covering)
        step = pd.Timedelta(minutes=frequency)
        raw = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + index * step, notional=Decimal(1)
                )
                for index in range(count)
            ]
        )
        candles = raw[["timestamp", "notional"]].set_index("timestamp")
        original = TradeData.write(symbol, start, end, candles, raw_trades=raw)[0]
        self.assertTrue(original.ok)
        cleanup = trade_storage._clean_overlapping_trade_data_rows
        replacements = []

        def replace_then_clean(*, rows, **kwargs):
            if rows and not replacements:
                for index in range(count):
                    lower = start + index * step
                    replacements.extend(
                        TradeData.write(
                            symbol, lower, lower + step, candles, raw_trades=raw
                        )
                    )
            return cleanup(rows=rows, **kwargs)

        with patch.object(
            trade_storage,
            "_clean_overlapping_trade_data_rows",
            side_effect=replace_then_clean,
        ):
            deleted = clean_trade_data_overlaps(symbol, start, end)
        self.assertEqual(deleted, 0)
        rows = list(TradeData.objects.filter(symbol=symbol))
        self.assertEqual(len(rows), count)
        self.assertTrue(all(row.ok for row in rows))
        self.assertTrue(all(row.frequency == frequency for row in rows))
        for row in rows:
            self.assertFalse(row.get_data_frame(FileData.RAW).empty)

    def test_cleanup_inside_outer_transaction_preserves_files_until_commit(self):
        for rollback in (False, True):
            with self.subTest(rollback=rollback):
                symbol = self.get_symbol(save_raw=True, save_aggregated=True)
                start = self.timestamp_from
                end = start + pd.Timedelta("1min")
                raw = pd.DataFrame(
                    [self.get_random_trade(timestamp=start, notional=Decimal(1))]
                )
                candles = raw[["timestamp", "notional"]].set_index("timestamp")
                original = TradeData.write(symbol, start, end, candles, raw_trades=raw)[
                    0
                ]
                self.assertTrue(original.ok)
                storage = original.raw_data.storage
                with transaction.atomic():
                    replacement = TradeData.write(
                        symbol, start, end, candles, raw_trades=raw
                    )[0]
                    call_command(
                        "clean_trade_data",
                        "--code-name",
                        symbol.code_name,
                        "--date-from",
                        start.strftime("%Y-%m-%d"),
                        "--time-from",
                        start.strftime("%H:%M"),
                        "--date-to",
                        end.strftime("%Y-%m-%d"),
                        "--time-to",
                        end.strftime("%H:%M"),
                    )
                    for field in symbol.trade_data_fields:
                        self.assertTrue(storage.exists(getattr(original, field).name))
                    if rollback:
                        transaction.set_rollback(True)
                saved = TradeData.objects.get(symbol=symbol)
                self.assertEqual(saved.pk, original.pk if rollback else replacement.pk)
                self.assertTrue(saved.ok)
                for field in symbol.trade_data_fields:
                    self.assertFalse(saved.get_data_frame(field).empty)
                    self.assertEqual(
                        storage.exists(getattr(original, field).name), rollback
                    )
                clean_unlinked_trade_data_files(symbol, start, end)
                for field in symbol.trade_data_fields:
                    self.assertEqual(
                        storage.exists(getattr(replacement, field).name), not rollback
                    )

    def test_unlinked_cleanup_preserves_replacement_during_storage_listing(self):
        symbol = self.get_symbol(save_raw=True, save_aggregated=True)
        start = self.timestamp_from
        end = start + pd.Timedelta("1h")
        raw = self.get_raw(start, price=Decimal(100), notional=Decimal(1), tick_rule=1)
        candles = raw[["timestamp", "notional"]].set_index("timestamp")
        original = TradeData.write(symbol, start, end, candles, raw_trades=raw)[0]
        storage = original.raw_data.storage
        listdir = storage.listdir
        replacements = []

        def replace_then_list(directory):
            if not replacements:
                replacements.extend(
                    TradeData.write(symbol, start, end, candles, raw_trades=raw)
                )
            return listdir(directory)

        with patch.object(storage, "listdir", side_effect=replace_then_list):
            clean_unlinked_trade_data_files(symbol, start, end)

        replacement = TradeData.objects.get(symbol=symbol)
        self.assertEqual(replacements, [replacement])
        self.assertTrue(replacement.ok)
        for field in symbol.trade_data_fields:
            stored = getattr(replacement, field)
            self.assertTrue(stored.storage.exists(stored.name))
            self.assertFalse(replacement.get_data_frame(field).empty)

    def test_cleanup_coordinates_with_uncommitted_uploads(self):
        for rollback in (False, True):
            with self.subTest(rollback=rollback):
                self.check_concurrent_cleanup(rollback)

    def check_concurrent_cleanup(self, rollback):
        symbol = self.get_symbol()
        start = self.timestamp_from
        end = start + pd.Timedelta("2min")

        def write(minute):
            raw = pd.DataFrame(
                [
                    {
                        "uid": "test",
                        "timestamp": minute,
                        "nanoseconds": 0,
                        "price": Decimal(100),
                        "volume": Decimal(100),
                        "notional": Decimal(1),
                        "tickRule": 1,
                        "ticks": 1,
                    }
                ]
            )
            candles = pd.DataFrame(
                [{"timestamp": minute, "notional": Decimal(1)}]
            ).set_index("timestamp")
            return TradeData.write(
                symbol, minute, minute + pd.Timedelta("1min"), candles, raw_trades=raw
            )[0]

        original = write(start)
        storage = original.raw_data.storage
        save, listdir = storage.save, storage.listdir
        uploaded, listed, release = Event(), Event(), Event()
        new_names = []

        def upload(*args, **kwargs):
            name = save(*args, **kwargs)
            new_names.append(name)
            uploaded.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release the upload")
            return name

        def list_files(directory):
            result = listdir(directory)
            listed.set()
            return result

        def writer():
            try:
                with transaction.atomic():
                    write(start + pd.Timedelta("1min"))
                    if rollback:
                        transaction.set_rollback(True)
            finally:
                connections["default"].close()

        def cleaner():
            try:
                clean_unlinked_trade_data_files(symbol, start, end)
            except OperationalError as error:
                if connections["default"].vendor != "sqlite" or "locked" not in str(
                    error
                ):
                    raise
                # Shared-memory SQLite fails on contention instead of waiting.
                return False
            finally:
                connections["default"].close()
            return True

        with (
            patch.object(storage, "save", side_effect=upload),
            patch.object(storage, "listdir", side_effect=list_files),
            ThreadPoolExecutor(max_workers=2) as workers,
        ):
            writing = workers.submit(writer)
            try:
                self.assertTrue(uploaded.wait(5))
                cleaning = workers.submit(cleaner)
                self.assertTrue(listed.wait(5))
                try:
                    cleaning.result(timeout=0.1)
                except TimeoutError:
                    pass
                self.assertTrue(storage.exists(new_names[0]))
            finally:
                release.set()
            writing.result(timeout=5)
            if not cleaning.result(timeout=5):
                clean_unlinked_trade_data_files(symbol, start, end)

        self.assertFalse(original.get_data_frame(FileData.RAW).empty)
        self.assertEqual(storage.exists(new_names[0]), not rollback)
        if not rollback:
            replacement = TradeData.objects.get(
                symbol=symbol, timestamp=start + pd.Timedelta("1min")
            )
            self.assertTrue(replacement.ok)
            self.assertFalse(replacement.get_data_frame(FileData.RAW).empty)
