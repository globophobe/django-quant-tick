from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from django.core.files.base import ContentFile
from django.db import connection, transaction
from django.test import TestCase

from quant_tick.constants import Exchange, FileData, Frequency
from quant_tick.lib import aggregate_candle, get_min_time, get_next_time
from quant_tick.models import CandleData, TimeBasedCandle, TradeData
from quant_tick.services.check_trade_data import trade_totals
from quant_tick.storage import (
    clean_trade_data_overlaps,
    clean_unlinked_trade_data_files,
    convert_trade_data,
    convert_trade_data_to_daily,
)
from quant_tick.tests.base import BaseWriteTradeDataTest


class TradeCompactionTest(BaseWriteTradeDataTest, TestCase):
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
        with self.assertLogs("quant_tick.services.trade_compaction", "WARNING") as logs:
            convert_trade_data_to_daily(
                symbol, timestamp_from, timestamp_from + pd.Timedelta("1h")
            )
        (warning,) = logs.records
        self.assertIsNone(warning.exc_info)
        self.assertIn(source_rows[30].timestamp.isoformat(), warning.getMessage())
        self.assertIn("differs from saved totals", warning.getMessage())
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
                "quant_tick.services.trade_compaction.close_old_task_connections",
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

    def test_unverified_minute_warns_once_without_a_traceback(self):
        symbol = self.get_symbol(
            exchange=Exchange.COINBASE, save_raw=False, significant_trade_filter=1
        )
        start = get_min_time(self.timestamp_from, "1h")
        end = start + pd.Timedelta("1h")
        missing = start + pd.Timedelta("9min")
        minutes = pd.date_range(start, end, freq="min", inclusive="left")
        candles = pd.DataFrame({"notional": Decimal(0)}, index=minutes.drop(missing))
        candles.loc[start, "notional"] = Decimal(1)
        raw = self.get_raw(start, price=Decimal(100), notional=Decimal(1))
        TradeData.write(symbol, start, missing, candles, raw_trades=raw)
        TradeData.write(symbol, missing, end, candles, raw_trades=pd.DataFrame())
        rows = TradeData.objects.filter(symbol=symbol)
        self.assertIsNone(rows.get(timestamp=missing).ok)
        saved = list(rows.values())

        with self.assertLogs("quant_tick.services.trade_compaction", "WARNING") as logs:
            convert_trade_data_to_daily(symbol, start, end)

        (warning,) = logs.records
        self.assertEqual(warning.levelname, "WARNING")
        self.assertIsNone(warning.exc_info)
        message = warning.getMessage()
        self.assertIn(str(symbol), message)
        self.assertIn(missing.isoformat(), message)
        self.assertIn("filtered_data", message)
        self.assertIn("zero activity", message)
        self.assertEqual(list(rows.values()), saved)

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

        with transaction.atomic(), patch.object(connection, "close") as close:
            convert_trade_data_to_daily(symbol, start, end)
        close.assert_not_called()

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

    def test_compaction_rechecks_the_requested_day_after_a_rewrite(self):
        symbol = self.get_symbol(save_raw=False)
        start = self.timestamp_from
        end = start + pd.Timedelta("1d")
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=symbol,
                    timestamp=start + pd.Timedelta(hours=i),
                    frequency=Frequency.HOUR,
                    ok=True,
                )
                for i in range(24)
            ]
        )
        hours = TradeData.objects.filter(symbol=symbol, frequency=Frequency.HOUR)
        self.assertTrue(TradeData.objects.has_timestamps(symbol, start, end))
        # A retry replaces the first hours before the compactor reads its sources.
        hours.filter(timestamp__lt=start + pd.Timedelta("2h")).delete()
        convert_trade_data(symbol, hours, start, end)

        self.assertEqual(TradeData.objects.filter(symbol=symbol).count(), 22)
        self.assertFalse(
            TradeData.objects.has_timestamps(symbol, end, end + pd.Timedelta("2h"))
        )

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

    def test_compaction_rejects_overlapping_target_before_upload(self):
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
            self.assertRaisesRegex(RuntimeError, "TradeData changed during compaction"),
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
