from unittest.mock import patch

from django.db import transaction
from django.test import TestCase, override_settings

from quant_tick.constants import FileData
from quant_tick.models import (
    AdaptiveCandle,
    CandleCache,
    CandleData,
    ConstantCandle,
    TimeBasedCandle,
    TradeData,
)
from quant_tick.services.aggregate_candles import MAX_CALLBACK_CANDLE_GAP
from quant_tick.tests.base import BaseSymbolTest

from .base import DAY, HOUR, MINUTE, collect_derived, ticks, write


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class CandleRebuildTest(BaseSymbolTest, TestCase):
    def test_historical_trade_writes_rebuild_failed_unknown_and_missing_minutes(self):
        for status in (False, None, "missing", True):
            with self.subTest(status=status):
                symbol = self.get_symbol(save_raw=True)
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={"source_data": FileData.RAW, "window": "3min"},
                )
                for minute, price in ((0, 100), (2, 110)):
                    at = DAY + minute * MINUTE
                    write(symbol, at, MINUTE, ticks([price], start=at))
                if status != "missing":
                    row = write(
                        symbol, DAY + MINUTE, MINUTE, ticks([120], start=DAY + MINUTE)
                    )
                    TradeData.objects.filter(pk=row.pk).update(ok=status)
                candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MINUTE)
                self.assertTrue(CandleData.objects.filter(candle=candle).exists())
                write(symbol, DAY + MINUTE, MINUTE, ticks([350], start=DAY + MINUTE))
                self.assertFalse(CandleData.objects.filter(candle=candle).exists())
                checkpoint = CandleCache.objects.get(candle=candle, frequency=0)
                self.assertEqual(
                    checkpoint.timestamp + checkpoint.frequency * MINUTE, DAY + MINUTE
                )
                write(
                    symbol,
                    DAY + 3 * MINUTE,
                    MINUTE,
                    ticks([130], start=DAY + 3 * MINUTE),
                )
                collect_derived(candle, DAY + 3 * MINUTE, DAY + 4 * MINUTE)
                candle.refresh_from_db()
                result = CandleData.objects.get(candle=candle)
                self.assertEqual(
                    (result.timestamp, result.high, result.ticks), (DAY, 350, 3)
                )

    def test_failed_generation_keeps_the_rollback_checkpoint(
        self,
    ):
        symbol = self.get_symbol(save_raw=True)
        candle = TimeBasedCandle.objects.create(
            symbol=symbol, json_data={"source_data": FileData.RAW, "window": "1min"}
        )
        write(symbol, DAY, MINUTE, ticks([100]))
        collect_derived(candle, DAY, DAY + MINUTE)
        write(symbol, DAY, MINUTE, ticks([110]))
        self.assertFalse(CandleData.objects.filter(candle=candle).exists())
        caches = list(CandleCache.objects.filter(candle=candle).values())
        with (
            patch.object(
                TimeBasedCandle, "write_data", side_effect=RuntimeError("write failed")
            ),
            self.assertRaisesRegex(RuntimeError, "write failed"),
        ):
            collect_derived(candle, DAY, DAY + MINUTE)
        candle.refresh_from_db()
        self.assertFalse(CandleData.objects.filter(candle=candle).exists())
        self.assertEqual(
            list(CandleCache.objects.filter(candle=candle).values()), caches
        )
        collect_derived(candle, DAY, DAY + MINUTE)
        candle.refresh_from_db()
        self.assertEqual(CandleData.objects.get(candle=candle).close, 110)

    def test_failed_trade_write_restores_candles_and_checkpoints(self):
        symbol = self.get_symbol(save_raw=True)
        candle = self.threshold(symbol, 1)
        original = write(symbol, DAY, MINUTE, ticks([100]))
        collect_derived(candle, DAY, DAY + MINUTE)
        saved = list(CandleData.objects.filter(candle=candle).values())
        caches = list(CandleCache.objects.filter(candle=candle).values())
        with self.assertRaisesRegex(RuntimeError, "rollback"), transaction.atomic():
            write(symbol, DAY, MINUTE, ticks([110]))
            self.assertFalse(CandleData.objects.filter(candle=candle).exists())
            raise RuntimeError("rollback")
        candle.refresh_from_db()
        self.assertEqual(TradeData.objects.get(symbol=symbol).pk, original.pk)
        self.assertEqual(list(CandleData.objects.filter(candle=candle).values()), saved)
        self.assertEqual(
            list(CandleCache.objects.filter(candle=candle).values()), caches
        )

    def test_series_roll_back_independently_to_the_earliest_changed_input(self):
        symbol = self.get_symbol(save_raw=True)
        first, second = self.threshold(symbol, 1), self.threshold(symbol, 2)
        for minute in range(4):
            at = DAY + minute * MINUTE
            write(symbol, at, MINUTE, ticks([100], start=at))
        for candle in (first, second):
            collect_derived(candle, DAY, DAY + 4 * MINUTE)
        second.is_active = False
        second.save(update_fields=["is_active"])
        for minute in (2, 1, 3):
            at = DAY + minute * MINUTE
            write(symbol, at, MINUTE, ticks([100 + minute], start=at))
        for candle in (first, second):
            candle.refresh_from_db()
        self.assertEqual(CandleData.objects.filter(candle=first).count(), 1)
        self.assertFalse(CandleData.objects.filter(candle=second).exists())
        collect_derived(first, DAY + MINUTE, DAY + 4 * MINUTE)
        first.refresh_from_db()
        second.refresh_from_db()
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=first).values_list("close", flat=True)
            ),
            [100, 101, 102, 103],
        )
        self.assertFalse(CandleData.objects.filter(candle=second).exists())
        collect_derived(second, DAY + MINUTE, DAY + 4 * MINUTE)
        second.refresh_from_db()
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=second).values_list("close", flat=True)
            ),
            [101, 103],
        )

    def threshold(self, symbol, size):
        return ConstantCandle.objects.create(
            symbol=symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "target_value": size,
            },
        )

    def test_adaptive_retry_preserves_days_without_rebuildable_warmup(self):
        symbol = self.get_symbol(save_raw=True)
        candle = AdaptiveCandle.objects.create(
            symbol=symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "moving_average_number_of_days": 1,
                "target_candles_per_day": 1,
                "cache_reset": 1440,
            },
        )
        day = 24 * HOUR
        old = write(symbol, DAY - day, day, ticks([100], start=DAY - day))
        for at in (DAY, DAY + day):
            write(symbol, at, day, ticks([100, 110], start=at))
        candle.candles(DAY, DAY + 2 * day)
        saved = list(CandleData.objects.filter(candle=candle).values())
        self.assertEqual(len(saved), 3)
        old.delete()
        with self.assertRaisesRegex(ValueError, "(warmup|partition|aggregate)"):
            candle.candles(DAY, DAY + 2 * day, retry=True)
        self.assertEqual(list(CandleData.objects.filter(candle=candle).values()), saved)

    def test_completed_constant_bars_survive_nonretry_read_of_historical_cache(
        self,
    ):
        symbol = self.get_symbol(save_raw=True)
        candle = self.threshold(symbol, 3)
        for i, prices in enumerate(([100, 100, 100], [0, 90], [110])):
            ts = DAY + i * MINUTE
            write(symbol, ts, MINUTE, ticks(prices, start=ts))
        collect_derived(candle, DAY, DAY + 3 * MINUTE)
        saved = list(
            CandleData.objects.filter(candle=candle).values_list("timestamp", "close")
        )
        self.assertEqual([x[1] for x in saved], [100, 110])
        collect_derived(candle, DAY, DAY + MINUTE)
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list(
                    "timestamp", "close"
                )
            ),
            saved,
        )

    def test_constant_restart_preserves_series_start_and_threshold(self):
        symbol = self.get_symbol(save_raw=True)
        candle = self.threshold(symbol, 3)
        for i, prices in enumerate(([50], [0, 90], [110])):
            ts = DAY + i * MINUTE
            write(symbol, ts, MINUTE, ticks(prices, start=ts))
        collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 0)
        collect_derived(candle, DAY + 2 * MINUTE, DAY + 3 * MINUTE)
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list(
                    "timestamp", "close"
                )
            ),
            [(DAY + MINUTE, 110)],
        )

    def test_partial_uses_its_own_trades_at_a_shared_timestamp(self):
        symbol = self.get_symbol(save_raw=True)
        candle = self.threshold(symbol, 3)
        write(symbol, DAY, MINUTE, ticks([100, 100, 100, 0, 90], offsets=[0] * 5))
        write(symbol, DAY + MINUTE, MINUTE, ticks([110], start=DAY + MINUTE))
        collect_derived(candle, DAY, DAY + MINUTE)
        collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list(
                    "open", "close", "ticks"
                )
            ),
            [(100, 100, 3), (0, 110, 3)],
        )

    def test_resume_with_an_earlier_gap_and_all_recent_source_available(self):
        recent = DAY + 2 * HOUR
        symbol = self.get_symbol(save_raw=True)
        candle = TimeBasedCandle.objects.create(
            symbol=symbol,
            json_data={"source_data": FileData.RAW, "window": "2min"},
        )
        for index, prices in (
            (0, [100]),
            (1, [101]),
            (120, [0, 90]),
            (121, [110]),
        ):
            at = DAY + index * MINUTE
            write(symbol, at, MINUTE, ticks(prices, start=at))
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        collect_derived(candle, recent, recent + MINUTE, retry=True)
        try:
            collect_derived(candle, recent + MINUTE, recent + 2 * MINUTE)
            error = None
        except ValueError as exc:
            error = str(exc)
        collect_derived(candle, recent, recent + 2 * MINUTE, retry=True)
        self.assertEqual(
            CandleData.objects.get(candle=candle, timestamp=recent).ticks, 3
        )
        self.assertIsNone(error)

    def test_retry_strictly_before_first_trade_preserves_future_state(self):
        symbol = self.get_symbol(save_raw=True)
        candle = self.threshold(symbol, 1)
        for i, price in enumerate((100, 110)):
            at = DAY + i * MINUTE
            write(symbol, at, MINUTE, ticks([price], start=at))
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        saved = list(
            CandleData.objects.filter(candle=candle).values_list("timestamp", "close")
        )
        self.assertEqual(len(saved), 2)
        collect_derived(candle, DAY - 2 * HOUR, DAY - HOUR, retry=True)
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list(
                    "timestamp", "close"
                )
            ),
            saved,
        )

    def test_trade_repair_rebuilds_an_older_partial_candle(self):
        for before, after in (
            ([0, 90, 100, 110, 0], [0, 90, 110, 100, 0]),
            ([0, 90], [50, 0, 90]),
        ):
            with self.subTest(before=before, after=after):
                symbol = self.get_symbol(save_raw=True)
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={"source_data": FileData.RAW, "window": "2min"},
                )
                write(
                    symbol,
                    DAY,
                    MINUTE,
                    ticks(before, offsets=range(5, 5 + len(before))),
                )
                write(symbol, DAY + MINUTE, MINUTE, ticks([120], start=DAY + MINUTE))
                collect_derived(candle, DAY, DAY + MINUTE)
                write(symbol, DAY, MINUTE, ticks(after))
                collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
                result = CandleData.objects.get(candle=candle)
                self.assertEqual(
                    (result.open, result.ticks), (after[0], len(after) + 1)
                )

    def test_callback_resume_keeps_supported_gap_tolerance(self):
        symbol = self.get_symbol(save_raw=True)
        candle = TimeBasedCandle.objects.create(
            symbol=symbol,
            json_data={"source_data": FileData.RAW, "window": "4min"},
        )
        for i, prices in ((0, [0, 90]), (2, [100]), (3, [110])):
            at = DAY + i * MINUTE
            write(symbol, at, MINUTE, ticks(prices, start=at))
        candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MAX_CALLBACK_CANDLE_GAP)
        candle.candles(
            DAY + 3 * MINUTE, DAY + 4 * MINUTE, max_gap=MAX_CALLBACK_CANDLE_GAP
        )
        fields = ("open", "close", "ticks")
        actual = CandleData.objects.filter(candle=candle).values_list(*fields).get()
        candle.candles(
            DAY, DAY + 4 * MINUTE, retry=True, max_gap=MAX_CALLBACK_CANDLE_GAP
        )
        self.assertEqual(
            CandleData.objects.filter(candle=candle).values_list(*fields).get(),
            actual,
        )
