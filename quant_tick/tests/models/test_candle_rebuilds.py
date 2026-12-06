from decimal import Decimal
from io import StringIO
from unittest.mock import patch

import pandas as pd
from django.core.management import call_command
from django.db import connection
from django.test import TestCase, TransactionTestCase, override_settings

from quant_tick import storage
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

DAY = pd.Timestamp("2026-01-05T00:00Z")
HOUR, MINUTE = pd.Timedelta("1h"), pd.Timedelta("1min")


def ticks(prices, *, start=DAY, offsets=None, side=1):
    offsets = range(len(prices)) if offsets is None else offsets
    return pd.DataFrame(
        [
            {
                "uid": str(i + 1),
                "timestamp": start + pd.Timedelta(seconds=offset),
                "nanoseconds": 0,
                "price": Decimal(price),
                "volume": Decimal(price),
                "notional": Decimal(1),
                "tickRule": side,
            }
            for i, (price, offset) in enumerate(zip(prices, offsets, strict=True))
        ]
    )


def write(symbol, start, span, frame):
    reference = frame.groupby(frame.timestamp.dt.floor("min")).agg(
        notional=("notional", "sum"), volume=("volume", "sum"), trades=("uid", "count")
    )
    (row,) = TradeData.write(symbol, start, start + span, reference, raw_trades=frame)
    row.refresh_from_db()
    return row


def collect_derived(candle, start, end, *, retry=False):
    call_command(
        "candles",
        code_name=[candle.code_name],
        date_from=start.strftime("%Y-%m-%d"),
        time_from=start.strftime("%H:%M"),
        date_to=end.strftime("%Y-%m-%d"),
        time_to=end.strftime("%H:%M"),
        retry=retry,
        stdout=StringIO(),
    )


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class CandleRebuildTest(BaseSymbolTest, TestCase):
    def threshold(self, symbol, size):
        return ConstantCandle.objects.create(
            symbol=symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "target_value": size,
            },
        )

    def legacy(self, candle, at):
        row = CandleCache.objects.get(candle=candle, timestamp=at)
        state = row.json_data["next"]
        self.assertIn("varianceOpen", state)
        state.pop("varianceOpen", None)
        state.pop("varianceClose", None)
        row.save(update_fields=["json_data"])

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

    def test_completed_constant_bars_survive_nonretry_read_of_historical_legacy_cache(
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
        self.legacy(candle, DAY + MINUTE)
        collect_derived(candle, DAY, DAY + MINUTE)
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list(
                    "timestamp", "close"
                )
            ),
            saved,
        )

    def test_legacy_constant_restart_preserves_series_start_and_threshold(self):
        for old_cache in (False, True):
            with self.subTest(old_cache=old_cache):
                symbol = self.get_symbol(api_symbol=str(old_cache), save_raw=True)
                candle = self.threshold(symbol, 3)
                for i, prices in enumerate(([50], [0, 90], [110])):
                    ts = DAY + i * MINUTE
                    write(symbol, ts, MINUTE, ticks(prices, start=ts))
                collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
                self.assertEqual(CandleData.objects.filter(candle=candle).count(), 0)
                if old_cache:
                    self.legacy(candle, DAY + MINUTE)
                collect_derived(candle, DAY + 2 * MINUTE, DAY + 3 * MINUTE)
                self.assertEqual(
                    list(
                        CandleData.objects.filter(candle=candle).values_list(
                            "timestamp", "close"
                        )
                    ),
                    [(DAY + MINUTE, 110)],
                )

    def test_legacy_partial_uses_its_own_trades_at_a_shared_timestamp(self):
        symbol = self.get_symbol(save_raw=True)
        candle = self.threshold(symbol, 3)
        write(symbol, DAY, MINUTE, ticks([100, 100, 100, 0, 90], offsets=[0] * 5))
        write(symbol, DAY + MINUTE, MINUTE, ticks([110], start=DAY + MINUTE))
        collect_derived(candle, DAY, DAY + MINUTE)
        self.legacy(candle, DAY)
        collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list(
                    "open", "close", "ticks"
                )
            ),
            [(100, 100, 3), (0, 110, 3)],
        )

    def test_legacy_resume_with_an_earlier_gap_and_all_recent_source_available(self):
        recent = DAY + 2 * HOUR
        for old_cache in (False, True):
            with self.subTest(old_cache=old_cache):
                symbol = self.get_symbol(api_symbol=str(old_cache), save_raw=True)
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
                if old_cache:
                    self.legacy(candle, recent)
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

    def test_legacy_recovery_preserves_state_when_partial_trade_history_changes(self):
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
                self.legacy(candle, DAY)
                saved = list(CandleCache.objects.filter(candle=candle).values())
                write(symbol, DAY, MINUTE, ticks(after))
                with self.assertRaisesRegex(ValueError, "do not match"):
                    collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
                self.assertEqual(
                    list(CandleCache.objects.filter(candle=candle).values()), saved
                )
                self.assertFalse(CandleData.objects.filter(candle=candle).exists())
                collect_derived(candle, DAY, DAY + 2 * MINUTE, retry=True)
                result = CandleData.objects.get(candle=candle)
                self.assertEqual(
                    (result.open, result.ticks), (after[0], len(after) + 1)
                )

    def test_legacy_callback_recovery_keeps_supported_gap_tolerance(self):
        results = []
        for legacy in (False, True):
            symbol = self.get_symbol(save_raw=True)
            candle = TimeBasedCandle.objects.create(
                symbol=symbol,
                json_data={"source_data": FileData.RAW, "window": "4min"},
            )
            for i, prices in ((0, [0, 90]), (2, [100]), (3, [110])):
                at = DAY + i * MINUTE
                write(symbol, at, MINUTE, ticks(prices, start=at))
            candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MAX_CALLBACK_CANDLE_GAP)
            if legacy:
                self.legacy(candle, DAY + 2 * MINUTE)
            candle.candles(
                DAY + 3 * MINUTE, DAY + 4 * MINUTE, max_gap=MAX_CALLBACK_CANDLE_GAP
            )
            fields = ("open", "close", "ticks", "realized_variance")
            actual = CandleData.objects.filter(candle=candle).values_list(*fields).get()
            candle.candles(
                DAY, DAY + 4 * MINUTE, retry=True, max_gap=MAX_CALLBACK_CANDLE_GAP
            )
            self.assertEqual(
                CandleData.objects.filter(candle=candle).values_list(*fields).get(),
                actual,
            )
            results.append(actual)
        self.assertEqual(results[0], results[1])


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class CandleRetryConcurrencyTest(BaseSymbolTest, TransactionTestCase):
    def test_partition_writes_recheck_gap_and_pending_candle_sources(self):
        for correction in ("gap", "partial"):
            with self.subTest(correction=correction):
                symbol = self.get_symbol(save_raw=True)
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={
                        "source_data": FileData.RAW,
                        "window": "3min",
                    },
                )
                for minute, price in ((0, 100), (2, 110)):
                    at = DAY + minute * MINUTE
                    write(symbol, at, MINUTE, ticks([price], start=at))
                original = TimeBasedCandle.aggregate
                changed = False

                def aggregate(
                    instance,
                    start,
                    end,
                    *args,
                    original=original,
                    correction=correction,
                    symbol=symbol,
                    **kwargs,
                ):
                    nonlocal changed
                    result = original(instance, start, end, *args, **kwargs)
                    if start == DAY + 2 * MINUTE and not changed:
                        changed = True
                        self.assertFalse(connection.in_atomic_block)
                        at = DAY + MINUTE if correction == "gap" else DAY
                        write(symbol, at, MINUTE, ticks([350], start=at))
                    return result

                with (
                    patch.object(TimeBasedCandle, "aggregate", aggregate),
                    self.assertRaisesRegex(RuntimeError, "Trade source changed"),
                ):
                    candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MINUTE)
                self.assertTrue(changed)
                self.assertFalse(CandleData.objects.filter(candle=candle).exists())
                if correction == "partial":
                    with self.assertRaisesRegex(ValueError, "do not match"):
                        candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MINUTE)
                candle.candles(DAY, DAY + 3 * MINUTE, retry=True, max_gap=MINUTE)
                row = CandleData.objects.get(candle=candle)
                self.assertEqual(
                    (row.high, row.ticks), (350, 3 if correction == "gap" else 2)
                )

    def test_adaptive_write_rechecks_threshold_history(self):
        symbol = self.get_symbol(save_raw=True)
        day = 24 * HOUR
        old = DAY - day
        write(symbol, old, day, ticks([100], start=old))
        write(symbol, DAY, MINUTE, ticks([100, 110]))
        candle = AdaptiveCandle.objects.create(
            symbol=symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "moving_average_number_of_days": 1,
                "target_candles_per_day": 1,
            },
        )
        original = AdaptiveCandle.get_cache_data

        def update_threshold(instance, *args):
            result = original(instance, *args)
            write(symbol, old, day, ticks([100, 110], start=old))
            return result

        with (
            patch.object(AdaptiveCandle, "get_cache_data", update_threshold),
            self.assertRaisesRegex(RuntimeError, "Trade source changed"),
        ):
            candle.candles(DAY, DAY + MINUTE)
        self.assertFalse(CandleData.objects.filter(candle=candle).exists())
        candle.candles(DAY, DAY + MINUTE)
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 1)

    def test_pending_adaptive_candle_keeps_earlier_warmup_sources(self):
        symbol = self.get_symbol(save_raw=True)
        day = 24 * HOUR
        write(symbol, DAY - day, day, ticks([100, 100], start=DAY - day))
        for at in (DAY, DAY + day):
            write(symbol, at, day, ticks([100], start=at))
        candle = AdaptiveCandle.objects.create(
            symbol=symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "moving_average_number_of_days": 1,
                "target_candles_per_day": 1,
            },
        )
        original = AdaptiveCandle.aggregate

        def correct_warmup(instance, start, *args, **kwargs):
            result = original(instance, start, *args, **kwargs)
            if start == DAY + day:
                write(symbol, DAY - day, day, ticks([100], start=DAY - day))
            return result

        with (
            patch.object(AdaptiveCandle, "aggregate", correct_warmup),
            self.assertRaisesRegex(RuntimeError, "Trade source changed"),
        ):
            candle.candles(DAY, DAY + 2 * day)
        self.assertFalse(CandleData.objects.filter(candle=candle).exists())
        candle.candles(DAY, DAY + 2 * day, retry=True)
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 2)

    def test_retry_does_not_save_values_read_before_source_replacement(self):
        symbol = self.get_symbol(save_raw=True)
        write(symbol, DAY, MINUTE, ticks([100]))
        candle = TimeBasedCandle.objects.create(
            symbol=symbol, json_data={"source_data": FileData.RAW, "window": "1min"}
        )
        collect_derived(candle, DAY, DAY + MINUTE)
        saved = list(CandleCache.objects.filter(candle=candle).values())
        original = TimeBasedCandle.iter_all

        def replace_source(instance, *args, **kwargs):
            yield from original(instance, *args, **kwargs)
            self.assertFalse(connection.in_atomic_block)
            write(symbol, DAY, MINUTE, ticks([110]))

        with (
            patch.object(TimeBasedCandle, "iter_all", replace_source),
            self.assertRaisesRegex(RuntimeError, "Trade source changed"),
        ):
            collect_derived(candle, DAY, DAY + MINUTE, retry=True)
        self.assertEqual(
            list(CandleCache.objects.filter(candle=candle).values()), saved
        )
        collect_derived(candle, DAY, DAY + MINUTE, retry=True)
        self.assertEqual(CandleData.objects.get(candle=candle).close, 110)

    def test_daily_compaction_rechecks_complete_cache_after_overlapping_rebuild(self):
        symbol = self.get_symbol(save_raw=True)
        candle = ConstantCandle.objects.create(
            symbol=symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "target_value": 1,
            },
        )
        for i in range(24):
            at = DAY + i * HOUR
            write(symbol, at, HOUR, ticks([100 + i], start=at))
        collect_derived(candle, DAY, DAY + 24 * HOUR)
        original = storage.has_timestamps
        rebuilt = False

        def replace_cache(start, end, existing):
            nonlocal rebuilt
            complete = original(start, end, existing)
            if complete and not rebuilt:
                rebuilt = True
                self.assertFalse(connection.in_atomic_block)
                collect_derived(candle, DAY, DAY + HOUR, retry=True)
            return complete

        with patch.object(storage, "has_timestamps", replace_cache):
            storage.convert_candle_cache_to_daily(candle)
        self.assertTrue(rebuilt)
        self.assertEqual(
            list(
                CandleCache.objects.filter(candle=candle).values_list(
                    "frequency", flat=True
                )
            ),
            [60],
        )
        collect_derived(candle, DAY, DAY + 24 * HOUR)
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 24)

    def test_newer_completed_rebuild_survives_earlier_prepared_retry(self):
        symbol = self.get_symbol(save_raw=True)
        write(symbol, DAY, MINUTE, ticks([100]))
        candle = TimeBasedCandle.objects.create(
            symbol=symbol, json_data={"source_data": FileData.RAW, "window": "1min"}
        )
        end = DAY + MINUTE
        collect_derived(candle, DAY, end)

        def close():
            return CandleData.objects.get(candle=candle).close

        self.assertEqual(close(), 100)
        old_iter = TimeBasedCandle.iter_all

        def one_later_rebuild(instance, *args, **kwargs):
            yield from old_iter(instance, *args, **kwargs)
            write(symbol, DAY, MINUTE, ticks([110]))
            with patch.object(TimeBasedCandle, "iter_all", old_iter):
                collect_derived(candle, DAY, end, retry=True)
            self.assertFalse(connection.in_atomic_block)
            self.assertEqual(close(), 110)

        with (
            patch.object(TimeBasedCandle, "iter_all", one_later_rebuild),
            self.assertRaisesRegex(RuntimeError, "state changed"),
        ):
            collect_derived(candle, DAY, end, retry=True)
        self.assertEqual(
            list(
                TradeData.objects.get(symbol=symbol).get_data_frame(FileData.RAW).price
            ),
            [110],
        )
        collect_derived(candle, DAY, end)
        self.assertEqual(close(), 110)
