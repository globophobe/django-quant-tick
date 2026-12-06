import shutil
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import product
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pandas as pd
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.db import IntegrityError, OperationalError, connections, transaction
from django.test import TestCase, TransactionTestCase, override_settings

from quant_tick import storage as trade_storage
from quant_tick.constants import Exchange, FileData, Frequency, SampleType
from quant_tick.lib import (
    aggregate_candle,
    aggregate_trades,
    get_current_time,
    get_min_time,
    get_next_time,
    get_previous_time,
)
from quant_tick.models import (
    Candle,
    CandleCache,
    CandleData,
    TimeBasedCandle,
    TradeData,
)
from quant_tick.services.check_trade_data import trade_totals
from quant_tick.storage import (
    clean_trade_data_overlaps,
    clean_unlinked_trade_data_files,
    convert_candle_cache_to_daily,
    convert_trade_data,
    convert_trade_data_to_daily,
)

from .base import BaseRandomTradeTest, BaseSymbolTest, BaseWriteTradeDataTest


class TradeDataStorageTest(BaseWriteTradeDataTest, TestCase):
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

    def test_convert_trade_data_to_daily_compacts_complete_hour(self):
        symbol = self.get_symbol()
        timestamp_from = get_min_time(self.timestamp_from, "1h")

        data_frames = []
        for minute in range(60):
            ts_from = timestamp_from + pd.Timedelta(f"{minute}min")
            ts_to = ts_from + pd.Timedelta("1min")
            df = self.get_raw(ts_from)
            TradeData.write(symbol, ts_from, ts_to, pd.DataFrame([]), raw_trades=df)
            data_frames.append(df)

        source_rows = list(TradeData.objects.all())
        self.assertEqual(len(source_rows), 60)
        first = source_rows[0]
        candles = pd.DataFrame([row.json_data["candle"] for row in source_rows])
        source_files = [
            (row.raw_data.storage, row.raw_data.name) for row in source_rows
        ]

        damaged = source_rows[30].raw_data
        with damaged.storage.open(damaged.name, "rb") as stored:
            original = stored.read()
        with damaged.storage.open(damaged.name, "wb") as stored:
            stored.write(TradeData.prepare_data(data_frames[30].iloc[:0]).read())
            stored.truncate()
        saved = list(TradeData.objects.filter(symbol=symbol).values())
        with self.assertLogs("quant_tick.storage", level="WARNING"):
            convert_trade_data_to_daily(
                symbol, timestamp_from, timestamp_from + pd.Timedelta("1h")
            )
        self.assertEqual(list(TradeData.objects.filter(symbol=symbol).values()), saved)
        with damaged.storage.open(damaged.name, "wb") as stored:
            stored.write(original)
            stored.truncate()

        events = []
        read_data_frame = TradeData.get_data_frame

        def record_read(instance, *args, **kwargs):
            events.append("read")
            return read_data_frame(instance, *args, **kwargs)

        with (
            patch.object(
                TradeData, "get_data_frame", autospec=True, side_effect=record_read
            ),
            patch(
                "quant_tick.storage.close_old_connections",
                side_effect=lambda: events.append("refresh"),
            ),
        ):
            convert_trade_data_to_daily(
                symbol, timestamp_from, get_next_time(timestamp_from, value="1h")
            )
        self.assertEqual(events, ["read"] * 60 + ["refresh"])

        trades = list(TradeData.objects.all())
        self.assertEqual(len(trades), 1)

        raw = pd.concat(data_frames).drop(columns=["uid"]).reset_index(drop=True)
        data = trades[0]
        self.assertEqual(data.frequency, Frequency.HOUR)
        self.assertEqual(data.uid, first.uid)
        self.assertEqual(set(data.json_data), {"candle"})
        self.assertRegex(
            Path(data.raw_data.name).name,
            rf"^{timestamp_from:%H%M}-{int(Frequency.HOUR)}m-[0-9a-f]{{32}}\.parquet$",
        )
        self.assertTrue(data.get_data_frame(FileData.RAW).equals(raw))
        for storage, name in source_files:
            self.assertTrue(storage.exists(name))
        with self.captureOnCommitCallbacks(execute=True):
            clean_unlinked_trade_data_files(
                symbol,
                timestamp_from,
                timestamp_from + pd.Timedelta("1h"),
            )
        for storage, name in source_files:
            self.assertFalse(storage.exists(name))
        candle = data.json_data["candle"]
        self.assertEqual(candle["timestamp"], candles.iloc[0].timestamp)
        self.assertEqual(candle["open"], candles.iloc[0].open)
        self.assertEqual(candle["high"], candles.high.max())
        self.assertEqual(candle["low"], candles.low.min())
        self.assertEqual(candle["close"], candles.iloc[-1].close)
        self.assertEqual(candle["volume"], candles.volume.sum())
        self.assertEqual(candle["buyVolume"], candles.buyVolume.sum())
        self.assertEqual(candle["notional"], candles.notional.sum())
        self.assertEqual(candle["buyNotional"], candles.buyNotional.sum())
        self.assertEqual(candle["ticks"], candles.ticks.sum())
        self.assertEqual(candle["buyTicks"], candles.buyTicks.sum())

    def test_fileless_compaction_preserves_totals_across_quiet_minutes(self):
        symbol = self.get_symbol(exchange=Exchange.BITFINEX, save_raw=False)
        start = get_min_time(self.timestamp_from, "1h")
        end = start + pd.Timedelta("1h")
        for minute in range(60):
            timestamp = start + pd.Timedelta(minutes=minute)
            raw = (
                self.get_raw(timestamp, price=Decimal(100), notional=Decimal(1))
                if minute == 17
                else pd.DataFrame([])
            )
            candles = (
                raw[["timestamp", "volume", "notional"]].set_index("timestamp")
                if len(raw)
                else pd.DataFrame([])
            )
            row = TradeData.write(
                symbol,
                timestamp,
                timestamp + pd.Timedelta("1min"),
                candles,
                raw_trades=raw,
            )[0]
            self.assertTrue(row.ok)
            self.assertFalse(row.raw_data.name)
        before, _ = trade_totals(symbol, start, end)
        self.assertEqual(
            before,
            {"volume": Decimal(100), "notional": Decimal(1), "ticks": Decimal(1)},
        )

        convert_trade_data_to_daily(symbol, start, end)

        after, flags = trade_totals(symbol, start, end)
        self.assertEqual(after, before)
        self.assertEqual(flags, {"True": 1})
        row = TradeData.objects.get(symbol=symbol)
        self.assertEqual(row.frequency, Frequency.HOUR)
        self.assertEqual(row.json_data["candle"]["open"], Decimal(100))

    def test_negative_reported_totals_survive_compaction_and_overlap_cleanup(self):
        for save_raw in (False, True):
            with self.subTest(save_raw=save_raw):
                symbol = self.get_symbol(
                    api_symbol=f"negative-{save_raw}", save_raw=save_raw
                )
                start = get_min_time(self.timestamp_from, "1h")
                end = start + pd.Timedelta("1h")
                frame = self.get_raw(start, price=Decimal(100), notional=Decimal(-1))
                payload = aggregate_candle(
                    frame, min_volume_exponent=1, min_notional_exponent=1
                )
                for minute in range(60):
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start + pd.Timedelta(minutes=minute),
                        frequency=1,
                        ok=True,
                        json_data={"candle": payload} if minute == 0 else None,
                        raw_data=TradeData.prepare_data(frame)
                        if save_raw and minute == 0
                        else "",
                    )
                convert_trade_data_to_daily(symbol, start, end)
                compacted = TradeData.objects.get(symbol=symbol)
                self.assertEqual(compacted.frequency, Frequency.HOUR)
                self.assertEqual(compacted.json_data["candle"]["volume"], Decimal(-100))
                self.assertEqual(compacted.json_data["candle"]["notional"], Decimal(-1))
                for minute in range(60):
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start + pd.Timedelta(minutes=minute),
                        frequency=1,
                        ok=True,
                        json_data={"candle": payload} if minute == 0 else None,
                        raw_data=TradeData.prepare_data(frame)
                        if save_raw and minute == 0
                        else "",
                    )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 60)
                self.assertEqual(TradeData.objects.get(symbol=symbol).pk, compacted.pk)
                clean_unlinked_trade_data_files(symbol, start, end)

    def test_fileless_compaction_keeps_verified_minutes_until_repair_succeeds(self):
        for exchange in (Exchange.COINBASE, Exchange.BITFINEX):
            with self.subTest(exchange=exchange):
                symbol = self.get_symbol(exchange=exchange, save_raw=False)
                start = get_min_time(self.timestamp_from, "1h")
                end = start + pd.Timedelta("1h")
                for minute in range(60):
                    timestamp = start + pd.Timedelta(minutes=minute)
                    raw = self.get_raw(
                        timestamp, price=Decimal(100), notional=Decimal(1)
                    )
                    candles = raw[["timestamp", "volume", "notional"]].set_index(
                        "timestamp"
                    )
                    row = TradeData.write(
                        symbol,
                        timestamp,
                        timestamp + pd.Timedelta("1min"),
                        candles
                        if minute < 59 or exchange == Exchange.BITFINEX
                        else pd.DataFrame([]),
                        raw_trades=raw if minute < 59 else pd.DataFrame([]),
                    )[0]
                    if minute < 59:
                        self.assertIs(row.ok, True)
                self.assertIs(row.ok, False if exchange == Exchange.BITFINEX else None)
                saved = list(TradeData.objects.filter(symbol=symbol).values())

                convert_trade_data_to_daily(symbol, start, end)

                self.assertEqual(
                    list(TradeData.objects.filter(symbol=symbol).values()), saved
                )
                TradeData.write(symbol, timestamp, end, candles, raw_trades=raw)
                convert_trade_data_to_daily(symbol, start, end)
                totals, flags = trade_totals(symbol, start, end)
                self.assertEqual(
                    totals,
                    {
                        "volume": Decimal(6000),
                        "notional": Decimal(60),
                        "ticks": Decimal(60),
                    },
                )
                self.assertEqual(flags, {"True": 1})

    def test_compaction_rebuilds_complete_daily_metrics_from_saved_trades(self):
        for condition in (
            "current",
            "legacy",
            "mixed_ticks",
            "missing_file",
            "truncated",
        ):
            with self.subTest(condition=condition):
                symbol = self.get_symbol(api_symbol=condition, save_raw=True)
                start = get_min_time(self.timestamp_from, "1d") - pd.Timedelta("2d")
                end = start + pd.Timedelta("1d")
                frames = []
                for hour in range(24):
                    timestamp = start + pd.Timedelta(hours=hour)
                    row = TradeData(
                        symbol=symbol,
                        timestamp=timestamp,
                        frequency=Frequency.HOUR,
                        ok=True,
                    )
                    if hour < 2:
                        raw = self.get_raw(
                            timestamp, price=Decimal(1000), notional=Decimal(1)
                        )
                        if condition == "mixed_ticks" and hour == 0:
                            raw = raw.drop(columns="ticks")
                        frames.append(raw)
                        payload = aggregate_candle(raw)
                        if condition == "legacy":
                            del payload["realizedVariance"]
                        row.json_data = {"candle": payload}
                        if hour != 1 or condition != "missing_file":
                            row.raw_data = TradeData.prepare_data(
                                raw.iloc[:0]
                                if hour == 1 and condition == "truncated"
                                else raw
                            )
                    row.save()

                before = list(TradeData.objects.filter(symbol=symbol).values())
                convert_trade_data_to_daily(symbol, start, end)
                if condition in ("missing_file", "truncated"):
                    self.assertEqual(
                        list(TradeData.objects.filter(symbol=symbol).values()), before
                    )
                    repaired = TradeData.objects.get(
                        symbol=symbol, timestamp=start + pd.Timedelta(hours=1)
                    )
                    repaired.raw_data.save(
                        "repair.parquet", TradeData.prepare_data(frames[1])
                    )
                    convert_trade_data_to_daily(symbol, start, end)

                with self.captureOnCommitCallbacks(execute=True):
                    clean_unlinked_trade_data_files(symbol, start, end)
                expected = aggregate_candle(
                    pd.concat(frames), min_volume_exponent=1, min_notional_exponent=1
                )
                compacted = TradeData.objects.get(symbol=symbol)
                self.assertEqual(compacted.json_data["candle"], expected)
                self.assertEqual(compacted.json_data["candle"]["ticks"], 2)
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={
                        "source_data": FileData.RAW,
                        "window": "1d",
                        "min_volume_exponent": 1,
                        "min_notional_exponent": 1,
                    },
                )
                candle.candles(start, end)
                result = CandleData.objects.get(candle=candle)
                self.assertEqual(result.ticks, 2)
                self.assertEqual(
                    result.extra_data["roundVolume"], expected["roundVolume"]
                )
                self.assertEqual(
                    result.extra_data["roundNotional"], expected["roundNotional"]
                )

    def test_convert_trade_data_to_daily_compacts_complete_day(self):
        day_from = get_min_time(self.timestamp_from, "1d")
        cases = (
            ("all-true", [True] * 24, True),
            ("true-and-none", [True] * 23 + [None], None),
            ("all-none", [None] * 24, None),
            ("false-wins", [True] * 22 + [None, False], False),
        )

        for name, validation_states, expected in cases:
            with self.subTest(name=name):
                symbol = self.get_symbol(api_symbol=name, save_raw=False)
                for hour, ok in enumerate(validation_states):
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=day_from + pd.Timedelta(f"{hour}h"),
                        frequency=Frequency.HOUR,
                        ok=ok,
                    )

                convert_trade_data_to_daily(
                    symbol,
                    day_from,
                    day_from + pd.Timedelta("1d"),
                )

                trades = list(TradeData.objects.filter(symbol=symbol))
                self.assertEqual(len(trades), 1)
                self.assertEqual(trades[0].timestamp, day_from)
                self.assertEqual(trades[0].frequency, Frequency.DAY)
                self.assertIs(trades[0].ok, expected)

    def test_convert_trade_data_to_daily_does_not_compact_incomplete_day(self):
        symbol = self.get_symbol(save_raw=False)
        day_from = get_min_time(self.timestamp_from, "1d")

        for hour in range(4):
            TradeData.objects.create(
                symbol=symbol,
                timestamp=day_from + pd.Timedelta(f"{hour}h") + pd.Timedelta("1min"),
                frequency=Frequency.HOUR,
                ok=True,
            )
        for hour in range(4, 24):
            TradeData.objects.create(
                symbol=symbol,
                timestamp=day_from + pd.Timedelta(f"{hour}h"),
                frequency=Frequency.HOUR,
                ok=True,
            )

        convert_trade_data_to_daily(symbol, day_from, day_from + pd.Timedelta("1d"))

        trades = TradeData.objects.filter(symbol=symbol)
        self.assertFalse(trades.filter(frequency=Frequency.DAY).exists())
        self.assertEqual(trades.filter(frequency=Frequency.HOUR).count(), 24)

    def test_convert_trade_data_rolls_back_source_rows_on_failure(self):
        symbol = self.get_symbol()
        timestamp_from = get_min_time(self.timestamp_from, "1h")

        for minute in range(60):
            ts_from = timestamp_from + pd.Timedelta(f"{minute}min")
            ts_to = ts_from + pd.Timedelta("1min")
            df = self.get_raw(ts_from)
            TradeData.write(symbol, ts_from, ts_to, pd.DataFrame([]), raw_trades=df)

        queryset = TradeData.objects.filter(
            symbol=symbol,
            timestamp__gte=timestamp_from,
            timestamp__lt=get_next_time(timestamp_from, value="1h"),
            frequency=Frequency.MINUTE,
        )
        source_rows = list(queryset)
        source_files = [
            (row.raw_data.storage, row.raw_data.name) for row in source_rows
        ]
        original_delete = TradeData.delete
        delete_calls = 0

        def fail_second_delete(instance, *args, **kwargs):
            nonlocal delete_calls
            delete_calls += 1
            if delete_calls == 2:
                raise RuntimeError("boom")
            return original_delete(instance, *args, **kwargs)

        try:
            with (
                patch.object(TradeData, "delete", new=fail_second_delete),
                self.assertRaises(RuntimeError),
            ):
                convert_trade_data(
                    symbol,
                    queryset,
                    timestamp_from,
                    get_next_time(timestamp_from, value="1h"),
                )

            self.assertEqual(delete_calls, 2)
            self.assertEqual(
                TradeData.objects.filter(
                    symbol=symbol,
                    frequency=Frequency.MINUTE,
                ).count(),
                60,
            )
            self.assertFalse(
                TradeData.objects.filter(
                    symbol=symbol,
                    frequency=Frequency.HOUR,
                ).exists()
            )
            for storage, name in source_files:
                self.assertTrue(storage.exists(name))
            storage, source_name = source_files[0]
            _, names = storage.listdir(str(Path(source_name).parent))
            unlinked = set(names) - {Path(name).name for _, name in source_files}
            self.assertEqual(len(unlinked), 1)
            self.assertRegex(
                unlinked.pop(),
                rf"^{timestamp_from:%H%M}-{int(Frequency.HOUR)}m-[0-9a-f]{{32}}\.parquet$",
            )
        finally:
            shutil.rmtree(Path("test-trades"), ignore_errors=True)

    def test_convert_trade_data_reserves_existing_target_before_upload(self):
        symbol = self.get_symbol()
        timestamp_from = get_min_time(self.timestamp_from, "1h")

        for minute in range(60):
            ts_from = timestamp_from + pd.Timedelta(f"{minute}min")
            TradeData.write(
                symbol,
                ts_from,
                ts_from + pd.Timedelta("1min"),
                pd.DataFrame([]),
                raw_trades=self.get_raw(ts_from),
            )

        queryset = TradeData.objects.filter(
            symbol=symbol,
            timestamp__gte=timestamp_from,
            timestamp__lt=timestamp_from + pd.Timedelta("1h"),
            frequency=Frequency.MINUTE,
        )
        target = TradeData(
            symbol=symbol,
            timestamp=timestamp_from,
            frequency=Frequency.HOUR,
        )
        target.raw_data.save("data.parquet", ContentFile(b"existing"), save=True)
        target_name = target.raw_data.name
        storage = target.raw_data.storage

        with (
            patch.object(storage, "save", wraps=storage.save) as save,
            self.assertRaises(IntegrityError),
        ):
            convert_trade_data(
                symbol,
                queryset,
                timestamp_from,
                timestamp_from + pd.Timedelta("1h"),
            )

        save.assert_not_called()
        with storage.open(target_name, "rb") as target_file:
            self.assertEqual(target_file.read(), b"existing")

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


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class TradeStorageConcurrencyTest(
    BaseRandomTradeTest, BaseSymbolTest, TransactionTestCase
):
    def test_fileless_partial_coverage_keeps_side_totals_and_first_trade_constraints(
        self,
    ):
        for conflict in (
            "sell_quantity",
            "empty_first_minute",
            "later_first_trade",
            "first_price",
        ):
            with self.subTest(conflict=conflict):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                minute_at = start + pd.Timedelta(minutes=30)
                trades = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=minute_at + pd.Timedelta(seconds=i + 5),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=-1,
                        )
                        for i in range(2)
                    ]
                )
                extra = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(minutes=40),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                    ]
                )
                correct = aggregate_candle(
                    pd.concat([trades, extra], ignore_index=True)
                )
                payload = aggregate_candle(trades)
                altered = dict(correct)
                if conflict == "sell_quantity":
                    altered.update(volume=Decimal(500), notional=Decimal(5))
                elif conflict == "empty_first_minute":
                    payload = None
                elif conflict == "first_price":
                    # The hour identifies this exact first trade, even without
                    # finer coverage for the quiet prefix of the hour.
                    payload["open"] = Decimal(110)
                else:
                    payload["timestamp"] = minute_at + pd.Timedelta(seconds=35)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=minute_at,
                    frequency=1,
                    ok=True,
                    json_data={"candle": payload} if payload else None,
                )
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={"candle": altered},
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                self.assertTrue(TradeData.objects.filter(pk=finer.pk).exists())
                finer.json_data = {"candle": aggregate_candle(trades)}
                finer.save(update_fields=["json_data"])
                covering.json_data = {"candle": correct}
                covering.save(update_fields=["json_data"])
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_fileless_partial_coverage_does_not_invent_positive_price_boundaries(self):
        for prices in ((0, 100, 110), (90, 100, 0)):
            with self.subTest(prices=prices):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                frames = []
                for i, price in enumerate(prices):
                    at = start + pd.Timedelta(
                        minutes=i + (57 if prices[-1] == 0 else 0)
                    )
                    frame = pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=at,
                                price=Decimal(100),
                                notional=Decimal(1),
                                tick_rule=1,
                            )
                        ]
                    )
                    frame["price"] = frame["volume"] = Decimal(price)
                    frames.append(frame)
                    if i != 1:
                        TradeData.objects.create(
                            symbol=symbol,
                            timestamp=at,
                            frequency=1,
                            ok=True,
                            json_data={"candle": aggregate_candle(frame)},
                        )
                TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={
                        "candle": aggregate_candle(pd.concat(frames, ignore_index=True))
                    },
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 2)

    def test_fileless_first_trade_anchors_the_first_positive_price_comparison(self):
        start = self.timestamp_from
        at = start + pd.Timedelta(minutes=30)
        symbol = self.get_symbol(save_raw=False)
        frame = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=at + pd.Timedelta(seconds=i + 5),
                    price=Decimal(price),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for i, price in enumerate((0, 110, 110))
            ]
        )
        frame.loc[0, ["price", "volume"]] = Decimal(0)
        frame.loc[2, "timestamp"] = start + pd.Timedelta(minutes=40)
        fine = TradeData.objects.create(
            symbol=symbol,
            timestamp=at,
            frequency=1,
            ok=True,
            json_data={"candle": aggregate_candle(frame.iloc[:2])},
        )
        for first_positive in (100, 110):
            coarse = frame.copy()
            coarse.loc[1, "price"] = coarse.loc[1, "volume"] = Decimal(first_positive)
            TradeData.objects.update_or_create(
                symbol=symbol,
                timestamp=start,
                frequency=60,
                defaults={
                    "ok": True,
                    "json_data": {"candle": aggregate_candle(coarse)},
                },
            )
            self.assertEqual(
                clean_trade_data_overlaps(symbol, start, start + pd.Timedelta(hours=1)),
                int(first_positive == 110),
            )
            self.assertEqual(
                TradeData.objects.filter(pk=fine.pk).exists(), first_positive != 110
            )

    def test_fileless_cleanup_preserves_sell_counts_and_adjacent_variance(self):
        for conflict in ("sells", "variance"):
            with self.subTest(conflict=conflict):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                frames = [
                    pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=start + pd.Timedelta(minutes=i),
                                price=Decimal(price),
                                notional=Decimal(1),
                                tick_rule=-1 if conflict == "sells" else 1,
                            )
                        ]
                    )
                    for i, price in enumerate((90, 110))
                ]
                for i, frame in enumerate(frames):
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start + pd.Timedelta(minutes=i),
                        frequency=1,
                        ok=True,
                        json_data={"candle": aggregate_candle(frame)},
                    )
                full = pd.concat(
                    [
                        *frames,
                        pd.DataFrame(
                            [
                                self.get_random_trade(
                                    timestamp=start + pd.Timedelta(minutes=30),
                                    price=Decimal(100),
                                    notional=Decimal(1),
                                    tick_rule=1,
                                )
                            ]
                        ),
                    ],
                    ignore_index=True,
                )
                expected = aggregate_candle(full)
                altered = dict(expected)
                if conflict == "sells":
                    altered.update(
                        buyTicks=3,
                        buyVolume=altered["volume"],
                        buyNotional=altered["notional"],
                    )
                else:
                    altered["realizedVariance"] = Decimal("0.02018")
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={"candle": altered},
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                covering.json_data = {"candle": expected}
                covering.save(update_fields=["json_data"])
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 2)

    def test_cleanup_and_compaction_preserve_first_trade_time(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                symbol = self.get_symbol(save_raw=compact)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                original = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(seconds=5),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                    ]
                )
                shifted = original.assign(timestamp=start + pd.Timedelta(seconds=35))
                minute = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=1,
                    ok=True,
                    json_data={"candle": aggregate_candle(original)},
                    **(
                        {"raw_data": TradeData.prepare_data(shifted)} if compact else {}
                    ),
                )
                if compact:
                    TradeData.objects.bulk_create(
                        [
                            TradeData(
                                symbol=symbol,
                                timestamp=start + pd.Timedelta(minutes=i),
                                frequency=1,
                                ok=True,
                            )
                            for i in range(1, 60)
                        ]
                    )
                    convert_trade_data(
                        symbol, TradeData.objects.filter(symbol=symbol), start, end
                    )
                    self.assertEqual(
                        TradeData.objects.filter(symbol=symbol).count(), 60
                    )
                    minute.raw_data.save(
                        "repaired-time.parquet", TradeData.prepare_data(original)
                    )
                    convert_trade_data(
                        symbol, TradeData.objects.filter(symbol=symbol), start, end
                    )
                    self.assertEqual(TradeData.objects.filter(symbol=symbol).count(), 1)
                else:
                    covering = TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start,
                        frequency=60,
                        ok=True,
                        json_data={"candle": aggregate_candle(shifted)},
                    )
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                    covering.json_data = minute.json_data
                    covering.save(update_fields=["json_data"])
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)
                self.assertEqual(
                    TradeData.objects.get(symbol=symbol).json_data["candle"][
                        "timestamp"
                    ],
                    start + pd.Timedelta(seconds=5),
                )

    def test_fileless_compaction_and_cleanup_keep_variance_across_zero_prices(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                frames = [
                    pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=start + pd.Timedelta(minutes=i),
                                price=Decimal(price),
                                notional=Decimal(1),
                                tick_rule=1,
                            )
                        ]
                    )
                    for i, price in enumerate((90, 0, 110))
                ]
                frames[1] = frames[1].assign(price=Decimal(0), volume=Decimal(0))
                for i, frame in enumerate(frames):
                    summary = aggregate_candle(frame)
                    # These summaries were already saved before boundary metadata existed.
                    summary = {
                        key: value
                        for key, value in summary.items()
                        if not key.startswith("variance")
                    }
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start + pd.Timedelta(minutes=i),
                        frequency=1,
                        ok=True,
                        json_data={"candle": summary},
                    )
                expected = aggregate_candle(pd.concat(frames, ignore_index=True))
                self.assertGreater(expected["realizedVariance"], Decimal("0.04"))
                if compact:
                    TradeData.objects.bulk_create(
                        [
                            TradeData(
                                symbol=symbol,
                                timestamp=start + pd.Timedelta(minutes=i),
                                frequency=1,
                                ok=True,
                            )
                            for i in range(3, 60)
                        ]
                    )
                    convert_trade_data(
                        symbol, TradeData.objects.filter(symbol=symbol), start, end
                    )
                else:
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start,
                        frequency=60,
                        ok=True,
                        json_data={"candle": expected},
                    )
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 3)
                summary = TradeData.objects.get(symbol=symbol).json_data["candle"]
                self.assertEqual(summary["low"], 0)
                self.assertAlmostEqual(
                    float(summary["realizedVariance"]),
                    float(expected["realizedVariance"]),
                    places=14,
                )

    def test_cleanup_and_compaction_compare_each_stored_representation(self):
        for compact in (False, True):
            with self.subTest(compact=compact):
                symbol = self.get_symbol(save_raw=True, save_aggregated=True)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                raw = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start,
                            price=Decimal(price),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                        for price in (90, 110)
                    ]
                )
                aggregated = aggregate_trades(raw)
                payload = {"candle": aggregate_candle(aggregated)}
                minute = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=1,
                    ok=True,
                    json_data=payload,
                    raw_data=TradeData.prepare_data(raw),
                    aggregated_data=TradeData.prepare_data(aggregated),
                )
                if compact:
                    TradeData.objects.bulk_create(
                        [
                            TradeData(
                                symbol=symbol,
                                timestamp=start + pd.Timedelta(minutes=i),
                                frequency=1,
                                ok=True,
                            )
                            for i in range(1, 60)
                        ]
                    )
                    convert_trade_data(
                        symbol, TradeData.objects.filter(symbol=symbol), start, end
                    )
                else:
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start,
                        frequency=60,
                        ok=True,
                        json_data=payload,
                        raw_data=TradeData.prepare_data(raw),
                        aggregated_data=TradeData.prepare_data(aggregated),
                    )
                    self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)
                self.assertFalse(TradeData.objects.filter(pk=minute.pk).exists())
                hour = TradeData.objects.get(symbol=symbol)
                self.assertEqual(
                    hour.get_data_frame(FileData.RAW).price.tolist(), [90, 110]
                )
                self.assertEqual(hour.json_data["candle"]["low"], 110)
                TradeData.objects.bulk_create(
                    [
                        TradeData(
                            symbol=symbol,
                            timestamp=start + pd.Timedelta(hours=i),
                            frequency=60,
                            ok=True,
                        )
                        for i in range(1, 24)
                    ]
                )
                self.assertEqual(
                    trade_totals(symbol, start, start + pd.Timedelta(days=1))[0][
                        "volume"
                    ],
                    200,
                )

    def test_compaction_preserves_prices_that_disagree_with_the_source_summary(self):
        symbol = self.get_symbol(save_raw=True)
        start, end = self.timestamp_from, self.timestamp_from + pd.Timedelta(hours=1)
        original = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + pd.Timedelta(seconds=i),
                    price=Decimal(price),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for i, price in enumerate((90, 110))
            ]
        )
        minute = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=1,
            ok=True,
            json_data={"candle": aggregate_candle(original)},
            raw_data=TradeData.prepare_data(
                original.assign(price=Decimal(100), volume=Decimal(100))
            ),
        )
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=symbol,
                    timestamp=start + pd.Timedelta(minutes=i),
                    frequency=1,
                    ok=True,
                )
                for i in range(1, 60)
            ]
        )
        convert_trade_data(symbol, TradeData.objects.filter(symbol=symbol), start, end)
        self.assertEqual(TradeData.objects.filter(symbol=symbol).count(), 60)
        minute.refresh_from_db()
        self.assertEqual(minute.json_data["candle"]["low"], 90)
        minute.raw_data.save("repaired.parquet", TradeData.prepare_data(original))
        convert_trade_data(symbol, TradeData.objects.filter(symbol=symbol), start, end)
        self.assertEqual(
            TradeData.objects.get(symbol=symbol).json_data["candle"]["low"], 90
        )

    def test_cleanup_checks_the_covering_files_own_saved_prices(self):
        symbol = self.get_symbol(save_raw=True)
        start, end = self.timestamp_from, self.timestamp_from + pd.Timedelta(hours=1)
        original = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + pd.Timedelta(seconds=i),
                    price=Decimal(price),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for i, price in enumerate((90, 110))
            ]
        )
        finer = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=1,
            ok=True,
            json_data={"candle": aggregate_candle(original)},
            raw_data=TradeData.prepare_data(original),
        )
        covering = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=60,
            ok=True,
            json_data={
                "candle": aggregate_candle(
                    original.assign(price=Decimal(100), volume=Decimal(100))
                )
            },
            raw_data=TradeData.prepare_data(original),
        )
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
        self.assertTrue(TradeData.objects.filter(pk=finer.pk).exists())
        covering.json_data = finer.json_data
        covering.save(update_fields=["json_data"])
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_fileless_cleanup_preserves_boundaries_precision_sides_and_variance(self):
        for ok, conflict in product(
            (True, None, False),
            (
                "open",
                "close",
                "precision",
                "buyTicks",
                "buyVolume",
                "buyNotional",
                "realizedVariance",
            ),
        ):
            with self.subTest(ok=ok, conflict=conflict):
                symbol = self.get_symbol(save_raw=False)
                start, end = (
                    self.timestamp_from,
                    self.timestamp_from + pd.Timedelta(hours=1),
                )
                at = start + pd.Timedelta(minutes=59 if conflict == "close" else 0)
                raw = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=at + pd.Timedelta(seconds=i),
                            price=Decimal(price),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                        for i, price in enumerate((90, 110))
                    ]
                )
                summary = aggregate_candle(raw)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=at,
                    frequency=1,
                    ok=ok,
                    json_data={"candle": summary},
                )
                full = raw
                if conflict in ("open", "close"):
                    extra = pd.DataFrame(
                        [
                            self.get_random_trade(
                                timestamp=start + pd.Timedelta(minutes=30),
                                price=Decimal(100),
                                notional=Decimal(1),
                                tick_rule=1,
                            )
                        ]
                    )
                    full = pd.concat(
                        [extra, raw] if conflict == "close" else [raw, extra],
                        ignore_index=True,
                    )
                expected = aggregate_candle(full)
                altered = dict(expected)
                if conflict == "precision":
                    altered["low"] += Decimal(".00000001")
                elif conflict in ("open", "close"):
                    altered[conflict] = Decimal(100)
                elif conflict == "realizedVariance":
                    altered[conflict] += Decimal(".01")
                else:
                    altered[conflict] = 0
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={"candle": altered},
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                self.assertTrue(TradeData.objects.filter(pk=finer.pk).exists())
                covering.json_data = {"candle": expected}
                covering.save(update_fields=["json_data"])
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_cleanup_preserves_original_trade_prices_until_the_file_matches(self):
        for field, ok in product(
            (FileData.RAW, FileData.AGGREGATED), (True, None, False)
        ):
            with self.subTest(field=field, ok=ok):
                symbol = self.get_symbol(
                    save_raw=field == FileData.RAW,
                    save_aggregated=field == FileData.AGGREGATED,
                )
                start = self.timestamp_from
                original = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(seconds=i),
                            price=Decimal(price),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                        for i, price in enumerate((90, 110))
                    ]
                )
                extra = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start + pd.Timedelta(minutes=2),
                            price=Decimal(100),
                            notional=Decimal(1),
                            tick_rule=1,
                        )
                    ]
                )
                altered = original.assign(price=Decimal(100), volume=Decimal(100))
                covering_frame = pd.concat([altered, extra], ignore_index=True)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=1,
                    ok=ok,
                    json_data={"candle": aggregate_candle(original)}
                    if ok is not None
                    else None,
                    **{field: TradeData.prepare_data(original)},
                )
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=60,
                    ok=True,
                    json_data={"candle": aggregate_candle(covering_frame)},
                    **{field: TradeData.prepare_data(covering_frame)},
                )
                end = start + pd.Timedelta(hours=1)
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                finer.refresh_from_db()
                self.assertEqual(finer.get_data_frame(field).price.tolist(), [90, 110])
                repaired = pd.concat([original, extra], ignore_index=True)
                covering.json_data = {"candle": aggregate_candle(repaired)}
                getattr(covering, field).save(
                    "repaired.parquet", TradeData.prepare_data(repaired), save=True
                )
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)
                self.assertFalse(TradeData.objects.filter(pk=finer.pk).exists())
                self.assertEqual(
                    covering.get_data_frame(field).price.tolist(), [90, 110, 100]
                )

    def test_cleanup_preserves_conflicting_fileless_price_summaries(self):
        symbol = self.get_symbol(save_raw=False, save_aggregated=False)
        start = self.timestamp_from
        original = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + pd.Timedelta(seconds=i),
                    price=Decimal(price),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for i, price in enumerate((90, 110))
            ]
        )
        finer = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=1,
            ok=True,
            json_data={"candle": aggregate_candle(original)},
        )
        covering = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=60,
            ok=True,
            json_data={
                "candle": aggregate_candle(
                    original.assign(price=Decimal(100), volume=Decimal(100))
                )
            },
        )
        end = start + pd.Timedelta(hours=1)
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
        finer.refresh_from_db()
        self.assertEqual(finer.json_data["candle"]["low"], 90)
        self.assertEqual(finer.json_data["candle"]["high"], 110)
        covering.json_data = {"candle": aggregate_candle(original)}
        covering.save(update_fields=["json_data"])
        self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 1)

    def test_overlap_cleanup_requires_validated_coverage_for_each_file_type(self):
        for covering, frequency, count in (
            (Frequency.HOUR, Frequency.MINUTE, 60),
            (Frequency.DAY, Frequency.HOUR, 24),
        ):
            for condition in (
                "complete",
                "missing_raw",
                "missing_aggregate",
                "corrupt_raw",
                "corrupt_aggregate",
                "incomplete_raw",
                "incomplete_aggregate",
                "misplaced_raw",
                "misplaced_aggregate",
                "invalid",
                "unknown",
                "aggregate_only",
            ):
                with self.subTest(covering=covering, condition=condition):
                    symbol = self.get_symbol(save_raw=True, save_aggregated=True)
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
                    if condition == "aggregate_only":
                        symbol.save_raw = False
                    larger = TradeData.write(
                        symbol,
                        start,
                        end,
                        candles,
                        raw_trades=raw.iloc[:1] if condition == "invalid" else raw,
                    )[0]
                    self.assertEqual(larger.ok, condition != "invalid")
                    if condition == "unknown":
                        larger.ok = None
                        larger.save(update_fields=["ok"])
                    if condition == "aggregate_only":
                        self.assertFalse(larger.raw_data.name)
                        symbol.save_raw = True
                    finer = []
                    for index in range(count):
                        frame = raw.iloc[[index]]
                        finer.append(
                            TradeData.objects.create(
                                symbol=symbol,
                                timestamp=start + index * step,
                                frequency=frequency,
                                ok=True,
                                json_data={"candle": aggregate_candle(frame)},
                                raw_data=TradeData.prepare_data(frame),
                                aggregated_data=TradeData.prepare_data(
                                    aggregate_trades(frame)
                                ),
                            )
                        )
                    if condition in ("missing_raw", "missing_aggregate"):
                        field = getattr(
                            larger,
                            FileData.RAW
                            if condition == "missing_raw"
                            else FileData.AGGREGATED,
                        )
                        field.storage.delete(field.name)
                    if condition.startswith("corrupt_"):
                        field = getattr(
                            larger,
                            FileData.RAW
                            if condition == "corrupt_raw"
                            else FileData.AGGREGATED,
                        )
                        with field.storage.open(field.name, "wb") as output:
                            output.write(b"PAR1truncated")
                            output.truncate()
                    if condition.startswith(("incomplete_", "misplaced_")):
                        field = getattr(
                            larger,
                            FileData.RAW
                            if condition.endswith("raw")
                            else FileData.AGGREGATED,
                        )
                        frame = (
                            raw.copy()
                            if condition.startswith("misplaced_")
                            else raw.iloc[:1]
                        )
                        if condition.startswith("misplaced_"):
                            frame.loc[count // 2, "timestamp"] = frame.loc[
                                count // 2 - 1, "timestamp"
                            ]
                        if condition.endswith("aggregate"):
                            frame = aggregate_trades(frame)
                        with field.storage.open(field.name, "wb") as output:
                            output.write(TradeData.prepare_data(frame).read())
                            output.truncate()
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
                    expected = (
                        [larger]
                        if condition == "complete"
                        else finer
                        if condition.startswith("missing_")
                        else [larger, *finer]
                    )
                    rows = list(TradeData.objects.filter(symbol=symbol))
                    self.assertCountEqual(
                        [row.pk for row in rows], [row.pk for row in expected]
                    )
                    for row in rows:
                        if row.pk != larger.pk:
                            self.assertTrue(row.ok)
                        for field in symbol.trade_data_fields:
                            if getattr(row, field).name:
                                if row.pk == larger.pk and condition == (
                                    "corrupt_raw"
                                    if field == FileData.RAW
                                    else "corrupt_aggregate"
                                ):
                                    with self.assertRaises((OSError, ValueError)):
                                        row.get_data_frame(field)
                                    continue
                                self.assertFalse(row.get_data_frame(field).empty)
                    if condition == "complete":
                        self.assertEqual(
                            len(rows[0].get_data_frame(FileData.RAW)), count
                        )
                        for row in finer:
                            for field in symbol.trade_data_fields:
                                deleted = getattr(row, field)
                                self.assertFalse(deleted.storage.exists(deleted.name))

    def test_summary_only_cleanup_requires_matching_verified_totals(self):
        for complete in (False, True):
            with self.subTest(complete=complete):
                symbol = self.get_symbol(save_raw=False)
                start = self.timestamp_from
                end = start + pd.Timedelta("1h")
                raw = pd.DataFrame(
                    [
                        self.get_random_trade(
                            timestamp=start, price=Decimal(100), notional=Decimal(1)
                        )
                    ]
                )
                payload = aggregate_candle(raw)
                finer = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=Frequency.MINUTE,
                    ok=True,
                    json_data={"candle": payload},
                )
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=Frequency.HOUR,
                    ok=True,
                    json_data={"candle": payload} if complete else None,
                )

                call_command(
                    "clean_trade_data",
                    code_name=[symbol.code_name],
                    date_from=start.strftime("%Y-%m-%d"),
                    time_from="00:00",
                    date_to=end.strftime("%Y-%m-%d"),
                    time_to="01:00",
                )

                self.assertEqual(
                    TradeData.objects.filter(pk=finer.pk).exists(), not complete
                )
                covering.refresh_from_db()
                if complete:
                    self.assertEqual(
                        covering.json_data["candle"]["volume"], Decimal(100)
                    )
                else:
                    finer.refresh_from_db()
                    self.assertEqual(finer.json_data["candle"]["volume"], Decimal(100))

    def test_partial_signed_summaries_require_matching_totals_before_cleanup(self):
        for frequency, field, (values, conflict) in product(
            (Frequency.HOUR, Frequency.DAY),
            ("volume", "notional"),
            (([-30], -10), ([-100, 200], 120), ([100], 120)),
        ):
            with self.subTest(frequency=frequency, field=field, values=values):
                symbol = self.get_symbol(save_raw=False)
                start = self.timestamp_from
                end = start + pd.Timedelta(minutes=frequency)
                # A positive minute total can hide two signed trades, -100 and +200.
                ticks_per_row = 2 if values == [100] else 1
                totals = {
                    "ticks": ticks_per_row * len(values),
                    "volume": 100 * len(values),
                    "notional": len(values),
                    field: sum(values),
                }
                finer = [
                    TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start + pd.Timedelta(minutes=i),
                        frequency=1,
                        ok=True,
                        json_data={
                            "candle": {
                                "ticks": ticks_per_row,
                                "volume": 100,
                                "notional": 1,
                                field: value,
                            }
                        },
                    )
                    for i, value in enumerate(values)
                ]
                covering = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=start,
                    frequency=frequency,
                    ok=True,
                    json_data={"candle": totals | {field: conflict}},
                )
                existing = TradeData.objects.filter(pk__in=[row.pk for row in finer])
                self.assertEqual(clean_trade_data_overlaps(symbol, start, end), 0)
                self.assertEqual(existing.count(), len(values))
                covering.json_data = {"candle": totals}
                covering.save(update_fields=["json_data"])
                self.assertEqual(
                    clean_trade_data_overlaps(symbol, start, end), len(values)
                )
                self.assertFalse(existing.exists())

    def test_signed_partial_coverage_uses_exact_raw_intervals(self):
        symbol = self.get_symbol(save_raw=True)
        start = self.timestamp_from
        frame = pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=start + pd.Timedelta(minutes=i),
                    price=Decimal(100),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                | {"volume": Decimal(volume)}
                for i, volume in enumerate((-100, 200, 50))
            ]
        )
        for i in range(2):
            subset = frame.iloc[i : i + 1]
            row = TradeData.objects.create(
                symbol=symbol,
                timestamp=start + pd.Timedelta(minutes=i),
                frequency=1,
                ok=True,
                json_data={"candle": aggregate_candle(subset)},
            )
            row.raw_data.save("data.parquet", TradeData.prepare_data(subset), save=True)
        covering = TradeData.objects.create(
            symbol=symbol,
            timestamp=start,
            frequency=60,
            ok=True,
            json_data={"candle": aggregate_candle(frame)},
        )
        covering.raw_data.save("data.parquet", TradeData.prepare_data(frame), save=True)
        self.assertEqual(
            clean_trade_data_overlaps(symbol, start, start + pd.Timedelta(hours=1)), 2
        )
        self.assertEqual(TradeData.objects.filter(symbol=symbol).count(), 1)
        totals, _ = trade_totals(symbol, start, start + pd.Timedelta(hours=1))
        self.assertEqual(totals["volume"], 150)
        self.assertEqual(totals["ticks"], 3)

    def test_daily_cleanup_combines_disjoint_and_overlapping_summary_coverage(self):
        for overlap in (False, True):
            for complete in (False, True):
                with self.subTest(overlap=overlap, complete=complete):
                    symbol = self.get_symbol(save_raw=False)
                    start = self.timestamp_from
                    end = start + pd.Timedelta(days=1)
                    frames = []
                    for hour in range(24 if overlap else 23):
                        at = start + pd.Timedelta(hours=hour)
                        frame = pd.DataFrame(
                            [
                                self.get_random_trade(
                                    timestamp=at,
                                    price=Decimal(100),
                                    notional=Decimal(1),
                                    tick_rule=1,
                                )
                            ]
                        )
                        payload = (
                            {"candle": aggregate_candle(frame)}
                            if hour in (0, 23)
                            else None
                        )
                        TradeData.objects.create(
                            symbol=symbol,
                            timestamp=at,
                            frequency=60,
                            ok=True,
                            json_data=payload,
                        )
                        if hour == 0:
                            frames.append(frame)
                    for minute in range(60):
                        at = start + pd.Timedelta(hours=23, minutes=minute)
                        frame = pd.DataFrame(
                            [
                                self.get_random_trade(
                                    timestamp=at,
                                    price=Decimal(100),
                                    notional=Decimal(1),
                                    tick_rule=1,
                                )
                            ]
                        )
                        TradeData.objects.create(
                            symbol=symbol,
                            timestamp=at,
                            frequency=1,
                            ok=True,
                            json_data={"candle": aggregate_candle(frame)}
                            if minute == 0
                            else None,
                        )
                        if minute == 0:
                            frames.append(frame)
                    finer = list(TradeData.objects.filter(symbol=symbol).values())
                    covering = TradeData.objects.create(
                        symbol=symbol,
                        timestamp=start,
                        frequency=1440,
                        ok=True,
                        json_data={
                            "candle": aggregate_candle(
                                pd.concat(frames) if complete else frames[0]
                            )
                        },
                    )
                    clean_trade_data_overlaps(symbol, start, end)
                    remaining = TradeData.objects.filter(symbol=symbol).exclude(
                        pk=covering.pk
                    )
                    expected = (
                        []
                        if complete
                        else [
                            row
                            for row in finer
                            if not overlap or row["frequency"] == 60
                        ]
                    )
                    self.assertEqual(list(remaining.values()), expected)

    def test_cleanup_skips_malformed_file_and_continues_to_next_hour(self):
        symbol = self.get_symbol()
        start = self.timestamp_from - pd.Timedelta(days=1)
        finer = []
        for hour in range(2):
            at = start + pd.Timedelta(hours=hour)
            frame = pd.DataFrame(
                [
                    self.get_random_trade(
                        timestamp=at + pd.Timedelta(minutes=minute),
                        price=Decimal(100),
                        notional=Decimal(1),
                    )
                    for minute in range(60)
                ]
            )
            TradeData.objects.create(
                symbol=symbol,
                timestamp=at,
                frequency=60,
                ok=True,
                json_data={"candle": aggregate_candle(frame)},
                raw_data=TradeData.prepare_data(
                    frame.drop(columns="tickRule") if hour == 0 else frame
                ),
            )
            for minute in range(60):
                subset = frame.iloc[[minute]]
                row = TradeData.objects.create(
                    symbol=symbol,
                    timestamp=at + pd.Timedelta(minutes=minute),
                    frequency=1,
                    ok=True,
                    json_data={"candle": aggregate_candle(subset)},
                    raw_data=TradeData.prepare_data(subset),
                )
                finer.append((hour, row))
        with self.assertLogs("quant_tick.storage", level="WARNING"):
            call_command(
                "clean_trade_data",
                code_name=[symbol.code_name],
                date_from=start.strftime("%Y-%m-%d"),
                time_from="00:00",
                date_to=start.strftime("%Y-%m-%d"),
                time_to="02:00",
            )
        for hour, row in finer:
            self.assertEqual(TradeData.objects.filter(pk=row.pk).exists(), hour == 0)
            self.assertEqual(row.raw_data.storage.exists(row.raw_data.name), hour == 0)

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


class CandleCacheStorageTest(BaseSymbolTest, TestCase):
    def setUp(self):
        super().setUp()
        self.candle = Candle.objects.create(
            symbol=self.get_symbol(), json_data={"sample_type": SampleType.NOTIONAL}
        )

    def test_incomplete_day_does_not_scan_compacted_history(self):
        start = get_min_time(get_current_time(), "1d") - pd.Timedelta("91d")
        CandleCache.objects.create(
            candle=self.candle, timestamp=start, frequency=60, json_data={}
        )
        CandleCache.objects.bulk_create(
            [
                CandleCache(
                    candle=self.candle,
                    timestamp=start + pd.Timedelta(days=i),
                    frequency=1440,
                    json_data={},
                )
                for i in range(1, 91)
            ]
        )
        for _ in range(2):
            with self.assertNumQueries(1):
                convert_candle_cache_to_daily(self.candle)

    def test_convert_candle_cache_to_daily(self):
        timestamp_to = get_min_time(get_current_time(), value="1d")
        timestamp_from = get_previous_time(timestamp_to, value="1d")
        total = 24
        target_value = 25
        for value in range(total):
            ts = timestamp_from + pd.Timedelta(f"{value}h")
            val = value + 1
            expected_next = {
                "open": 0,
                "high": val,
                "low": -val,
                "close": 1,
                "volume": val * 1000,
                "buyVolume": val * 500,
                "notional": val * 100,
                "buyNotional": val * 50,
                "ticks": val * 10,
                "buyTicks": val * 5,
            }
            CandleCache.objects.create(
                candle=self.candle,
                timestamp=ts,
                frequency=Frequency.HOUR,
                json_data={
                    "sample_value": val,
                    "target_value": target_value,
                    "next": expected_next,
                },
            )
        convert_candle_cache_to_daily(self.candle)
        candle_cache = CandleCache.objects.filter(candle=self.candle)
        self.assertFalse(candle_cache.filter(frequency=Frequency.HOUR).exists())
        daily = candle_cache.filter(frequency=Frequency.DAY)
        self.assertEqual(daily.count(), 1)
        daily = daily[0]
        self.assertEqual(daily.timestamp, timestamp_from)
        self.assertEqual(daily.json_data["sample_value"], total)
        self.assertEqual(daily.json_data["target_value"], target_value)
        self.assertEqual(daily.json_data["next"], expected_next)

    def test_candle_cache_is_not_converted_to_daily_without_all_timestamps(self):
        timestamp_to = get_min_time(get_current_time(), value="1d")
        timestamp_from = get_previous_time(timestamp_to, value="1d")
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=timestamp_from,
            frequency=Frequency.HOUR,
            json_data={"sample_value": 0},
        )
        convert_candle_cache_to_daily(self.candle)
        candle_cache = CandleCache.objects.filter(candle=self.candle)
        self.assertFalse(candle_cache.filter(frequency=Frequency.DAY).exists())
        self.assertEqual(candle_cache.filter(frequency=Frequency.HOUR).count(), 1)

    def test_convert_candle_cache_to_daily_with_existing_daily_cache(self):
        timestamp_to = get_min_time(get_current_time(), value="1d")
        day_three_from = get_previous_time(timestamp_to, value="3d")
        day_two_from = get_previous_time(timestamp_to, value="2d")
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=timestamp_to,
            frequency=Frequency.DAY,
            json_data={"sample_value": 24},
        )
        for day_from in (day_three_from, day_two_from):
            for hour in range(24):
                CandleCache.objects.create(
                    candle=self.candle,
                    timestamp=day_from + pd.Timedelta(f"{hour}h"),
                    frequency=Frequency.HOUR,
                    json_data={"sample_value": hour + 1},
                )

        convert_candle_cache_to_daily(self.candle)

        candle_cache = CandleCache.objects.filter(candle=self.candle)
        self.assertEqual(candle_cache.filter(frequency=Frequency.DAY).count(), 3)
        self.assertFalse(
            candle_cache.filter(
                frequency=Frequency.HOUR,
                timestamp__gte=day_three_from,
                timestamp__lt=timestamp_to,
            ).exists()
        )

    def test_one_older_rebuilt_day_is_compacted_again(self):
        start = get_min_time(get_current_time(), "1d") - pd.Timedelta("3d")
        for day in (0, 2):
            CandleCache.objects.create(
                candle=self.candle,
                timestamp=start + pd.Timedelta(days=day),
                frequency=1440,
                json_data={"sample_value": 0},
            )
        for hour in range(24):
            CandleCache.objects.create(
                candle=self.candle,
                timestamp=start + pd.Timedelta(hours=hour),
                frequency=60,
                json_data={"sample_value": hour + 1},
            )
        for _ in range(2):
            convert_candle_cache_to_daily(self.candle)
            self.assertFalse(
                CandleCache.objects.filter(candle=self.candle, frequency=60).exists()
            )
            self.assertEqual(
                CandleCache.objects.get(
                    candle=self.candle, timestamp=start, frequency=1440
                ).json_data,
                {"sample_value": 24, "history_from": start},
            )
