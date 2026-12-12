from unittest.mock import patch

import pandas as pd
from django.core.files.base import ContentFile
from django.test import TestCase

from quant_tick.constants import FileData, Frequency
from quant_tick.lib import get_min_time
from quant_tick.models import TradeData
from quant_tick.storage import (
    clean_trade_data_overlaps,
    clean_unlinked_trade_data_files,
)
from quant_tick.tests.base import BaseWriteTradeDataTest


class TradeCleanupTest(BaseWriteTradeDataTest, TestCase):
    def test_clean_trade_data_overlaps_deletes_empty_hourly_and_minute_rows(self):
        symbol = self.get_symbol()
        day_from = get_min_time(self.timestamp_from, "1d")
        hour_from = day_from + pd.Timedelta("12h")
        minute_from = hour_from + pd.Timedelta("5min")

        TradeData.objects.create(
            symbol=symbol,
            timestamp=day_from,
            frequency=Frequency.DAY,
            ok=True,
        )
        TradeData.objects.create(
            symbol=symbol,
            timestamp=hour_from,
            frequency=Frequency.HOUR,
            ok=True,
        )
        TradeData.objects.create(
            symbol=symbol,
            timestamp=minute_from,
            frequency=Frequency.MINUTE,
            ok=True,
        )

        deleted = clean_trade_data_overlaps(
            symbol,
            hour_from + pd.Timedelta("1min"),
            hour_from + pd.Timedelta("2min"),
        )

        rows = list(
            TradeData.objects.filter(symbol=symbol).order_by("timestamp", "frequency")
        )
        self.assertEqual(deleted, 2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].timestamp, day_from)
        self.assertEqual(rows[0].frequency, Frequency.DAY)

    def test_clean_trade_data_overlaps_deletes_empty_minute_rows_covered_by_hour(self):
        symbol = self.get_symbol()
        day_from = get_min_time(self.timestamp_from, "1d")
        hour_from = day_from + pd.Timedelta("6h")
        minute_from = hour_from + pd.Timedelta("5min")

        TradeData.objects.create(
            symbol=symbol,
            timestamp=hour_from,
            frequency=Frequency.HOUR,
            ok=True,
        )
        TradeData.objects.create(
            symbol=symbol,
            timestamp=minute_from,
            frequency=Frequency.MINUTE,
            ok=True,
        )

        deleted = clean_trade_data_overlaps(
            symbol,
            minute_from,
            minute_from + pd.Timedelta("1min"),
        )

        rows = list(
            TradeData.objects.filter(symbol=symbol).order_by("timestamp", "frequency")
        )
        self.assertEqual(deleted, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].timestamp, hour_from)
        self.assertEqual(rows[0].frequency, Frequency.HOUR)

    def test_unlinked_cleanup_protects_full_day_and_each_file_field(self):
        symbol = self.get_symbol(save_raw=True, save_aggregated=True)
        day_from = get_min_time(self.timestamp_from, "1d")
        raw_storage = TradeData._meta.get_field(FileData.RAW).storage

        orphan = TradeData(
            symbol=symbol,
            timestamp=day_from,
            frequency=Frequency.DAY,
        )
        orphan_name = orphan.upload_path("raw", "data.parquet")
        raw_storage.save(orphan_name, ContentFile(b"orphan"))

        early = TradeData(
            symbol=symbol,
            timestamp=day_from + pd.Timedelta("1h"),
            frequency=Frequency.HOUR,
        )
        early.raw_data.save("data.parquet", ContentFile(b"early"), save=True)

        current = TradeData(
            symbol=symbol,
            timestamp=day_from + pd.Timedelta("12h"),
            frequency=Frequency.HOUR,
        )
        current.raw_data.save("data.parquet", ContentFile(b"current"), save=False)
        current.aggregated_data.save(
            "data.parquet",
            ContentFile(b"aggregated"),
            save=True,
        )

        late = TradeData(
            symbol=symbol,
            timestamp=day_from + pd.Timedelta("14h"),
            frequency=Frequency.HOUR,
        )
        late.raw_data.save("data.parquet", ContentFile(b"late"), save=True)

        following = TradeData(
            symbol=symbol,
            timestamp=day_from + pd.Timedelta("1d"),
            frequency=Frequency.DAY,
        )
        following.raw_data.save("data.parquet", ContentFile(b"following"), save=True)

        with self.captureOnCommitCallbacks(execute=True):
            clean_unlinked_trade_data_files(
                symbol,
                day_from + pd.Timedelta("12h"),
                day_from + pd.Timedelta("1d"),
            )

        self.assertFalse(raw_storage.exists(orphan_name))
        for row in (early, current, late, following):
            self.assertTrue(raw_storage.exists(row.raw_data.name))
        self.assertTrue(
            current.aggregated_data.storage.exists(current.aggregated_data.name)
        )

    def test_unlinked_cleanup_preserves_replacement_during_storage_listing(self):
        symbol = self.get_symbol(save_raw=True, save_aggregated=True)
        start = get_min_time(self.timestamp_from, "1h")
        end = start + pd.Timedelta("1h")
        raw = self.get_raw(start)
        candles = pd.DataFrame(
            [{"timestamp": start, "notional": raw.notional.sum()}]
        ).set_index("timestamp")
        original = TradeData.write(symbol, start, end, candles, raw_trades=raw)[0]
        storage = original.raw_data.storage
        listdir = storage.listdir
        replacements = []

        def replace_then_list(directory):
            if not replacements:
                with self.captureOnCommitCallbacks(execute=True):
                    replacements.extend(
                        TradeData.write(symbol, start, end, candles, raw_trades=raw)
                    )
            return listdir(directory)

        with (
            patch.object(storage, "listdir", side_effect=replace_then_list),
            self.captureOnCommitCallbacks(execute=True),
        ):
            clean_unlinked_trade_data_files(symbol, start, end)

        replacement = TradeData.objects.get(symbol=symbol)
        self.assertTrue(replacement.ok)
        for field in symbol.trade_data_fields:
            self.assertTrue(
                getattr(replacement, field).storage.exists(
                    getattr(replacement, field).name
                )
            )
            self.assertFalse(replacement.get_data_frame(field).empty)
