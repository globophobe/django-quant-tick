from inspect import GEN_CLOSED, getgeneratorstate
from unittest.mock import patch

from django.db import connection
from django.test import TransactionTestCase, override_settings
from django.urls import reverse

from quant_tick import storage
from quant_tick.constants import FileData
from quant_tick.controllers.candles import AggregationConflict
from quant_tick.models import (
    AdaptiveCandle,
    CandleCache,
    CandleData,
    ConstantCandle,
    TaskState,
    TimeBasedCandle,
    TradeData,
)
from quant_tick.services.aggregate_candles import (
    MAX_CALLBACK_CANDLE_GAP,
    aggregate_candle_data,
)
from quant_tick.tests.base import BaseSymbolTest

from .base import DAY, HOUR, MINUTE, collect_derived, seed_trades, ticks, write


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class CandleRetryConcurrencyTest(BaseSymbolTest, TransactionTestCase):
    def test_callback_resumes_at_conflicting_minute_after_daily_cache_compaction(self):
        day = 24 * HOUR
        midnight = DAY + day
        symbol = self.get_symbol()
        candle = AdaptiveCandle.objects.create(
            symbol=symbol,
            date_from=DAY.date(),
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "moving_average_number_of_days": 1,
                "target_candles_per_day": 24,
            },
        )
        seed_trades(symbol, DAY - day, day, ticks([100] * 24, start=DAY - day))
        for hour in range(24):
            at = DAY + hour * HOUR
            seed_trades(symbol, at, HOUR, ticks([100 + hour], start=at))
        candle.candles(DAY, midnight)
        for minute in range(2):
            at = midnight + minute * MINUTE
            seed_trades(symbol, at, MINUTE, ticks([150 + minute], start=at))

        original = AdaptiveCandle.aggregate
        attempts = []

        def compact_before_second_write(instance, start, *args, **kwargs):
            result = original(instance, start, *args, **kwargs)
            attempts.append(start)
            if len(attempts) == 2:
                self.assertFalse(connection.in_atomic_block)
                storage.convert_candle_cache_to_daily(instance)
            return result

        with (
            patch("quant_tick.views.aggregate_trades.api") as api,
            patch(
                "quant_tick.services.aggregate_candles.get_current_time",
                return_value=midnight + 2 * MINUTE,
            ),
            patch.object(AdaptiveCandle, "aggregate", compact_before_second_write),
        ):
            response = self.client.get(
                reverse("aggregate_trades", kwargs={"exchange": symbol.exchange}),
                {"api_symbol": symbol.api_symbol},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(api.call_count, 2)  # One trade retry and one gap pass.
        self.assertEqual(attempts, [midnight, midnight + MINUTE, midnight + MINUTE])
        caches = CandleCache.objects.filter(candle=candle)
        rows = CandleData.objects.filter(candle=candle)
        self.assertEqual(list(caches.values_list("frequency", flat=True)), [1440, 1, 1])
        self.assertEqual(
            list(rows.values_list("close", flat=True)), [*range(100, 124), 150, 151]
        )
        self.assertFalse(TaskState.objects.filter(next_fetch_at__isnull=False).exists())

    def test_repair_rechecks_warmup_for_a_skipped_initial_day(self):
        day = 24 * HOUR
        for route in ("command", "callback"):
            with self.subTest(route=route):
                symbol = self.get_symbol(api_symbol=route)
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=DAY.date(),
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": "notional",
                        "moving_average_number_of_days": 1,
                        "target_candles_per_day": 1,
                    },
                )
                missing = [DAY - day + h * HOUR for h in (12, 13)]
                for h in range(72):
                    at = DAY - day + h * HOUR
                    if at not in missing:
                        write(symbol, at, HOUR, ticks([100], start=at))
                collect_derived(candle, DAY, DAY + 2 * day)
                saved = list(CandleData.objects.filter(candle=candle).values())
                self.assertEqual(len(saved), 1)
                write(symbol, DAY - day, HOUR, ticks([101], start=DAY - day))
                original = AdaptiveCandle.get_cache_data
                inserted = False

                def complete_warmup(
                    instance,
                    timestamp,
                    data,
                    missing=missing,
                    symbol=symbol,
                    original=original,
                    **kwargs,
                ):
                    nonlocal inserted
                    if not inserted:
                        self.assertFalse(connection.in_atomic_block)
                        self.assertEqual(timestamp, DAY + day)
                        for at in missing:
                            write(symbol, at, HOUR, ticks([100], start=at))
                        inserted = True
                    return original(instance, timestamp, data, **kwargs)

                with patch.object(AdaptiveCandle, "get_cache_data", complete_warmup):
                    if route == "command":
                        with self.assertRaises(AggregationConflict):
                            collect_derived(candle, DAY, DAY + 2 * day)
                    else:
                        with patch(
                            "quant_tick.services.aggregate_candles.get_current_time",
                            return_value=DAY + 2 * day,
                        ):
                            aggregate_candle_data(
                                [
                                    {
                                        "exchange": symbol.exchange,
                                        "api_symbol": symbol.api_symbol,
                                    }
                                ]
                            )
                self.assertTrue(inserted)
                if route == "command":
                    self.assertFalse(CandleData.objects.filter(candle=candle).exists())
                    collect_derived(candle, DAY, DAY + 2 * day)
                candle.refresh_from_db()
                self.assertEqual(
                    list(
                        CandleData.objects.filter(candle=candle).values_list(
                            "timestamp", flat=True
                        )
                    ),
                    [DAY, DAY + day],
                )

    def test_retry_rechecks_returning_source_after_clamped_end(self):
        symbol = self.get_symbol(save_raw=True)
        candle = ConstantCandle.objects.create(
            symbol=symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "target_value": 1,
            },
        )
        write(symbol, DAY, MINUTE, ticks([100]))
        later = write(symbol, DAY + MINUTE, MINUTE, ticks([350], start=DAY + MINUTE))
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        saved = list(CandleData.objects.filter(candle=candle).values())
        later.delete()
        original = ConstantCandle.iter_all
        inserted = False

        def iterate(instance, *args, **kwargs):
            nonlocal inserted
            yield from original(instance, *args, **kwargs)
            if not inserted:
                self.assertFalse(connection.in_atomic_block)
                write(symbol, DAY + MINUTE, MINUTE, ticks([350], start=DAY + MINUTE))
                inserted = True

        with (
            patch.object(ConstantCandle, "iter_all", iterate),
            self.assertRaisesRegex(RuntimeError, "(Trade source|Candle state) changed"),
        ):
            collect_derived(candle, DAY, DAY + 2 * MINUTE, retry=True)
        self.assertTrue(inserted)
        self.assertEqual(
            list(CandleData.objects.filter(candle=candle).values()), saved[:1]
        )
        collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list("close", flat=True)
            ),
            [100, 350],
        )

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
                    self.assertRaisesRegex(
                        RuntimeError, "(Trade source|Candle state) changed"
                    ),
                ):
                    candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MINUTE)
                self.assertTrue(changed)
                self.assertFalse(CandleData.objects.filter(candle=candle).exists())
                candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MINUTE)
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

        def update_threshold(instance, *args, **kwargs):
            result = original(instance, *args, **kwargs)
            write(symbol, old, day, ticks([100, 110], start=old))
            return result

        # Keep the iterator alive so garbage collection cannot mask a leaked cursor.
        trades = candle.iter_all(DAY, DAY + MINUTE, include_skipped=True)
        with (
            patch.object(candle, "iter_all", return_value=trades),
            patch.object(AdaptiveCandle, "get_cache_data", update_threshold),
            self.assertRaisesRegex(RuntimeError, "(Trade source|Candle state) changed"),
        ):
            candle.candles(DAY, DAY + MINUTE)
        self.assertEqual(getgeneratorstate(trades), GEN_CLOSED)
        self.assertFalse(CandleData.objects.filter(candle=candle).exists())
        candle.candles(DAY, DAY + MINUTE)
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 1)

    def test_first_adaptive_callback_rechecks_earlier_history_eligibility(self):
        day = 24 * HOUR
        symbol = self.get_symbol()
        candle = AdaptiveCandle.objects.create(
            symbol=symbol,
            date_from=DAY.date(),
            json_data={
                "source_data": FileData.RAW,
                "sample_type": "notional",
                "moving_average_number_of_days": 1,
                "target_candles_per_day": 1,
            },
        )
        for hour in range(1, 24):
            at = DAY - day + hour * HOUR
            write(symbol, at, HOUR, ticks([100], start=at))
        for at in (DAY, DAY + day):
            write(symbol, at, day, ticks([100] * 24, start=at))
        original = AdaptiveCandle.get_cache_data
        inserted = False

        def insert_earlier_history(instance, timestamp, data, **kwargs):
            nonlocal inserted
            if not inserted:
                self.assertEqual(timestamp, DAY + day)
                self.assertFalse(connection.in_atomic_block)
                self.assertFalse(CandleCache.objects.filter(candle=candle).exists())
                at = DAY - day - HOUR
                write(symbol, at, HOUR, ticks([100], start=at))
                inserted = True
            return original(instance, timestamp, data, **kwargs)

        payload = [
            {
                "exchange": symbol.exchange,
                "api_symbol": symbol.api_symbol,
                "time_ago": 2 * day,
            }
        ]
        with (
            patch(
                "quant_tick.services.aggregate_candles.get_current_time",
                return_value=DAY + 2 * day,
            ),
            patch.object(AdaptiveCandle, "get_cache_data", insert_earlier_history),
        ):
            self.assertEqual(aggregate_candle_data(payload)["processed"], 1)
        self.assertTrue(inserted)
        state = TaskState.objects.get(
            exchange=symbol.exchange, api_symbol=symbol.api_symbol
        )
        self.assertIsNone(state.next_fetch_at)
        self.assertEqual(state.recent_error_count, 0)
        fresh = AdaptiveCandle.objects.create(
            symbol=symbol, date_from=DAY.date(), json_data=candle.json_data
        )
        fresh.candles(DAY, DAY + 2 * day, max_gap=MAX_CALLBACK_CANDLE_GAP)
        self.assertEqual(list(candle.get_candle_data()), list(fresh.get_candle_data()))
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 2)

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
            self.assertRaisesRegex(RuntimeError, "(Trade source|Candle state) changed"),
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
        original = TimeBasedCandle.iter_all

        def replace_source(instance, *args, **kwargs):
            yield from original(instance, *args, **kwargs)
            self.assertFalse(connection.in_atomic_block)
            write(symbol, DAY, MINUTE, ticks([110]))

        with (
            patch.object(TimeBasedCandle, "iter_all", replace_source),
            self.assertRaisesRegex(RuntimeError, "(Trade source|Candle state) changed"),
        ):
            collect_derived(candle, DAY, DAY + MINUTE, retry=True)
        self.assertFalse(CandleData.objects.filter(candle=candle).exists())
        checkpoint = CandleCache.objects.get(candle=candle)
        self.assertEqual((checkpoint.timestamp, checkpoint.frequency), (DAY, 0))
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

    def test_inserted_before_clipped_start(self):
        sym = self.get_symbol(save_raw=True)
        c = TimeBasedCandle.objects.create(
            symbol=sym, json_data={"source_data": FileData.RAW, "window": "1min"}
        )
        write(sym, DAY + MINUTE, MINUTE, ticks([110], start=DAY + MINUTE))
        old = TimeBasedCandle.iter_all
        fired = []

        def delayed(self, *args, **kwargs):
            yield from old(self, *args, **kwargs)
            if not fired:
                fired.append(True)
                write(sym, DAY, MINUTE, ticks([350], start=DAY))

        with (
            patch.object(TimeBasedCandle, "iter_all", new=delayed),
            self.assertRaisesRegex(RuntimeError, "(Trade source|Candle state) changed"),
        ):
            collect_derived(c, DAY, DAY + 2 * MINUTE, retry=True)
        self.assertTrue(fired)
        self.assertFalse(CandleData.objects.filter(candle=c).exists())
        collect_derived(c, DAY, DAY + 2 * MINUTE)
        self.assertEqual(
            list(CandleData.objects.filter(candle=c).values_list("close", flat=True)),
            [350, 110],
        )
