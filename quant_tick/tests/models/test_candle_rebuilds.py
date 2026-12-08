import json
from decimal import Decimal
from io import StringIO
from unittest.mock import patch

import pandas as pd
from django.core.management import call_command
from django.db import connection, transaction
from django.db.models.query import ValuesIterable
from django.test import TestCase, TransactionTestCase, override_settings
from django.test.utils import CaptureQueriesContext

from quant_tick import storage
from quant_tick.constants import Exchange, FileData
from quant_tick.lib import iter_chunks
from quant_tick.models import (
    AdaptiveCandle,
    CandleCache,
    CandleData,
    ConstantCandle,
    TaskState,
    TimeBasedCandle,
    TradeData,
)
from quant_tick.models.base import QuantTickEncoder
from quant_tick.models.trades import TradeDataQuerySet
from quant_tick.services.aggregate_candles import (
    MAX_CALLBACK_CANDLE_GAP,
    aggregate_candle_data,
)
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

    def legacy(self, candle, at):
        row = CandleCache.objects.get(candle=candle, timestamp=at)
        row.json_data.pop("sources", None)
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
                self.legacy(candle, DAY)
                write(symbol, DAY, MINUTE, ticks(after))
                collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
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
                ):
                    nonlocal inserted
                    if not inserted:
                        self.assertFalse(connection.in_atomic_block)
                        self.assertEqual(timestamp, DAY + day)
                        for at in missing:
                            write(symbol, at, HOUR, ticks([100], start=at))
                        inserted = True
                    return original(instance, timestamp, data)

                with (
                    patch.object(AdaptiveCandle, "get_cache_data", complete_warmup),
                    self.assertRaisesRegex(
                        RuntimeError, "(Trade source|Candle state) changed"
                    ),
                ):
                    if route == "command":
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
                candle.refresh_from_db()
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

        def update_threshold(instance, *args):
            result = original(instance, *args)
            write(symbol, old, day, ticks([100, 110], start=old))
            return result

        with (
            patch.object(AdaptiveCandle, "get_cache_data", update_threshold),
            self.assertRaisesRegex(RuntimeError, "(Trade source|Candle state) changed"),
        ):
            candle.candles(DAY, DAY + MINUTE)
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

        def insert_earlier_history(instance, timestamp, data):
            nonlocal inserted
            if not inserted:
                self.assertEqual(timestamp, DAY + day)
                self.assertFalse(connection.in_atomic_block)
                self.assertFalse(CandleCache.objects.filter(candle=candle).exists())
                at = DAY - day - HOUR
                write(symbol, at, HOUR, ticks([100], start=at))
                inserted = True
            return original(instance, timestamp, data)

        payload = [
            {
                "exchange": symbol.exchange,
                "api_symbol": symbol.api_symbol,
                "time_ago": 2 * day,
            }
        ]
        with patch(
            "quant_tick.services.aggregate_candles.get_current_time",
            return_value=DAY + 2 * day,
        ):
            with (
                patch.object(AdaptiveCandle, "get_cache_data", insert_earlier_history),
                self.assertRaisesRegex(
                    RuntimeError, "(Trade source|Candle state) changed"
                ),
            ):
                aggregate_candle_data(payload)
            self.assertFalse(CandleCache.objects.filter(candle=candle).exists())
            self.assertFalse(CandleData.objects.filter(candle=candle).exists())
            state = TaskState.objects.get(
                exchange=symbol.exchange, api_symbol=symbol.api_symbol
            )
            with patch("django.utils.timezone.now", return_value=state.next_fetch_at):
                self.assertEqual(aggregate_candle_data(payload)["processed"], 1)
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


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class CandleCheckpointInputsTest(BaseSymbolTest, TestCase):
    def model(self, cls, **fields):
        sym = self.get_symbol(save_raw=True)
        return (
            sym,
            cls.objects.create(
                symbol=sym, json_data=dict(source_data=FileData.RAW, **fields)
            ),
        )

    def state(self, c):
        return list(
            CandleData.objects.filter(candle=c)
            .order_by("timestamp", "pk")
            .values_list("timestamp", "ticks", "open", "high", "close")
        )

    def callback(self, symbol, end):
        with patch(
            "quant_tick.services.aggregate_candles.get_current_time", return_value=end
        ):
            result = aggregate_candle_data(
                [{"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}]
            )
        self.assertTrue(result["ok"])

    def test_mid_window_retry_retains_every_consumed_or_missing_minute(self):
        for first_minute in (0, 2):
            with self.subTest(first_minute=first_minute):
                symbol = self.get_symbol(api_symbol=f"opening-{first_minute}")
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={"source_data": FileData.RAW, "window": "5min"},
                )
                end = DAY + 5 * MINUTE
                for i in range(first_minute, 5):
                    at = DAY + i * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + i], start=at))
                collect_derived(candle, DAY + 2 * MINUTE, end, retry=True)
                self.assertEqual(self.state(candle)[0][0], DAY)
                self.assertEqual(self.state(candle)[0][1], 5 - first_minute)
                for i, price in ((0, 999), (1, 101)):
                    at = DAY + i * MINUTE
                    write(symbol, at, MINUTE, ticks([price], start=at))
                self.callback(symbol, end)
                self.assertEqual(self.state(candle), [(DAY, 5, 999, 999, 104)])

    def test_daily_compaction_preserves_an_extended_history_start(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                symbol = self.get_symbol(api_symbol=f"compaction-{legacy}")
                candle = TimeBasedCandle.objects.create(
                    symbol=symbol,
                    json_data={"source_data": FileData.RAW, "window": "1h"},
                )
                end = DAY + 25 * HOUR
                for i in range(25):
                    at = DAY + i * HOUR
                    write(symbol, at, HOUR, ticks([100 + i], start=at))
                collect_derived(candle, DAY + HOUR, end)
                if legacy:
                    for row in CandleCache.objects.filter(candle=candle):
                        row.json_data.pop("history_from", None)
                        row.save(update_fields=["json_data"])
                collect_derived(candle, DAY - HOUR, DAY + HOUR, retry=True)
                storage.convert_candle_cache_to_daily(candle)
                self.assertEqual(
                    CandleCache.objects.get(candle=candle, timestamp=DAY).frequency,
                    1440,
                )
                write(symbol, DAY - HOUR, HOUR, ticks([999], start=DAY - HOUR))
                candle.refresh_from_db()
                self.callback(symbol, end)
                fresh = TimeBasedCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, DAY - HOUR, end)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(len(self.state(candle)), 26)
                self.assertEqual(self.state(candle)[0][4], 999)

    def test_non_utc_api_command_and_callback_preserve_collection_and_repair(self):
        for kind, config in (
            (ConstantCandle, {"sample_type": "notional", "target_value": 2}),
            (TimeBasedCandle, {"window": "1min"}),
        ):
            for route in ("direct", "command", "callback"):
                with self.subTest(kind=kind.__name__, route=route):
                    symbol = self.get_symbol(api_symbol=f"{kind.__name__}-{route}")
                    candle = kind.objects.create(
                        symbol=symbol, json_data={"source_data": FileData.RAW, **config}
                    )
                    end = DAY + 4 * MINUTE
                    for i in range(4):
                        at = DAY + i * MINUTE
                        write(symbol, at, MINUTE, ticks([100 + i], start=at))
                    if route == "direct":
                        candle.candles(
                            DAY.tz_convert("Asia/Tokyo"), end.tz_convert("Asia/Tokyo")
                        )
                    elif route == "command":
                        lower, upper = (
                            DAY.tz_convert("Asia/Tokyo"),
                            end.tz_convert("Asia/Tokyo"),
                        )
                        call_command(
                            "candles",
                            code_name=[candle.code_name],
                            retry=True,
                            date_from=lower.strftime("%Y-%m-%d"),
                            time_from=lower.strftime("%H:%M%z"),
                            date_to=upper.strftime("%Y-%m-%d"),
                            time_to=upper.strftime("%H:%M%z"),
                            stdout=StringIO(),
                        )
                    else:
                        with patch(
                            "quant_tick.services.aggregate_candles.get_current_time",
                            return_value=end,
                        ):
                            result = aggregate_candle_data(
                                [
                                    {
                                        "exchange": symbol.exchange,
                                        "api_symbol": symbol.api_symbol,
                                        "timestamp_from": DAY.tz_convert("Asia/Tokyo"),
                                    }
                                ]
                            )
                        self.assertTrue(result["ok"])
                    fresh = kind.objects.create(
                        symbol=symbol, json_data=candle.json_data
                    )
                    collect_derived(fresh, DAY, end)
                    self.assertEqual(self.state(candle), self.state(fresh))
                    self.assertTrue(self.state(candle))
                    at = DAY + MINUTE
                    write(symbol, at, MINUTE, ticks([999], start=at))
                    self.callback(symbol, end)
                    collect_derived(fresh, DAY, end, retry=True)
                    self.assertEqual(self.state(candle), self.state(fresh))
                    self.assertTrue(any(row[3] == 999 for row in self.state(candle)))

    def test_weekly_repair_includes_its_first_partial_window(self):
        day = 24 * HOUR
        for saved_days in (2, 7):
            with self.subTest(saved_days=saved_days):
                symbol, candle = self.model(TimeBasedCandle, window="7d")
                candle.date_from = DAY.date()
                candle.save(update_fields=["date_from"])
                for i in range(saved_days):
                    at = DAY + i * day
                    write(symbol, at, day, ticks([100 + i], start=at))
                collect_derived(candle, DAY, DAY + saved_days * day, retry=True)
                at = DAY + day
                write(symbol, at, day, ticks([999], start=at))
                for i in range(saved_days, 9):
                    at = DAY + i * day
                    write(symbol, at, day, ticks([100 + i], start=at))
                collect_derived(candle, DAY + saved_days * day, DAY + 9 * day)
                candle.refresh_from_db()
                fresh = TimeBasedCandle.objects.create(
                    symbol=symbol, date_from=DAY.date(), json_data=candle.json_data
                )
                collect_derived(fresh, DAY, DAY + 9 * day, retry=True)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(self.state(candle)[0][3], 999)

    def test_verified_empty_repair_removes_the_opening_partial_window(self):
        day = 24 * HOUR
        symbol, candle = self.model(TimeBasedCandle, window="7d")
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])

        def empty(at):
            reference = pd.DataFrame(
                {"notional": [0], "volume": [0], "trades": [0]},
                index=pd.DatetimeIndex([at], name="timestamp"),
            )
            (row,) = TradeData.write(
                symbol, at, at + day, reference, raw_trades=ticks([0]).iloc[:0]
            )
            self.assertTrue(row.ok)

        for i in range(7):
            at = DAY + i * day
            if i in (1, 2):
                empty(at)
            else:
                write(symbol, at, day, ticks([100 + i], start=at))
        collect_derived(candle, DAY, DAY + 7 * day, retry=True)
        self.assertEqual(len(self.state(candle)), 1)
        self.assertLess(self.state(candle)[0][0], DAY)
        empty(DAY)
        collect_derived(candle, DAY, DAY + 7 * day, retry=True)
        candle.refresh_from_db()
        self.assertEqual(self.state(candle), [])
        write(symbol, DAY, day, ticks([500]))
        collect_derived(candle, DAY, DAY + 7 * day)
        self.assertEqual(self.state(candle)[0][2], 500)

    def test_prestart_trade_correction_does_not_expand_requested_history(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                symbol, candle = self.model(TimeBasedCandle, window="1min")
                symbol.api_symbol = f"prestart-{legacy}"
                symbol.save(update_fields=["api_symbol"])
                candle.date_from = DAY.date()
                candle.save(update_fields=["date_from"])
                start = DAY + 24 * HOUR
                write(symbol, DAY, MINUTE, ticks([50]))
                for i in range(2):
                    at = start + i * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + i], start=at))
                collect_derived(candle, start, start + 2 * MINUTE)
                if legacy:
                    # d65fd8c writes {} for these completed minute checkpoints.
                    CandleCache.objects.filter(candle=candle).update(json_data={})
                write(symbol, DAY, MINUTE, ticks([60]))
                candle.refresh_from_db()
                at = start + 2 * MINUTE
                write(symbol, at, MINUTE, ticks([102], start=at))
                self.callback(symbol, start + 3 * MINUTE)
                self.assertEqual(
                    [(row[0], row[4]) for row in self.state(candle)],
                    [(start + i * MINUTE, 100 + i) for i in range(3)],
                )

    def test_repair_rewinds_before_first_compacted_threshold_checkpoint(self):
        symbol, candle = self.model(
            ConstantCandle, sample_type="notional", target_value=3
        )
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])
        for hour in range(24):
            at = DAY + hour * HOUR
            write(symbol, at, HOUR, ticks([100 + hour], start=at, offsets=[1]))
        collect_derived(candle, DAY, DAY + 24 * HOUR)
        storage.convert_candle_cache_to_daily(candle)
        self.assertEqual(CandleCache.objects.get(candle=candle).frequency, 1440)
        at = DAY + 10 * HOUR
        write(symbol, at, HOUR, ticks([999], start=at, offsets=[1]))
        collect_derived(candle, DAY + 24 * HOUR, DAY + 25 * HOUR)
        fresh = ConstantCandle.objects.create(
            symbol=symbol, date_from=DAY.date(), json_data=candle.json_data
        )
        collect_derived(fresh, DAY, DAY + 24 * HOUR)
        candle.refresh_from_db()
        self.assertEqual(list(candle.get_candle_data()), list(fresh.get_candle_data()))
        bars = self.state(candle)
        self.assertEqual(
            (bars[3][0], bars[3][3]), (DAY + 9 * HOUR + pd.Timedelta(seconds=1), 999)
        )
        self.assertEqual(bars[4][0], DAY + 12 * HOUR + pd.Timedelta(seconds=1))

    def test_earlier_retry_resumes_regeneration_from_its_last_checkpoint(self):
        symbol, candle = self.model(
            ConstantCandle, sample_type="notional", target_value=1
        )
        for minute in range(7):
            at = DAY + minute * MINUTE
            write(symbol, at, MINUTE, ticks([100 + minute], start=at))
        collect_derived(candle, DAY, DAY + 7 * MINUTE)
        at = DAY + 4 * MINUTE
        write(symbol, at, MINUTE, ticks([444], start=at))
        collect_derived(candle, DAY, DAY + 2 * MINUTE, retry=True)
        self.assertEqual(len(self.state(candle)), 2)
        collect_derived(candle, at, DAY + 7 * MINUTE)
        fresh = ConstantCandle.objects.create(symbol=symbol, json_data=candle.json_data)
        collect_derived(fresh, DAY, DAY + 7 * MINUTE)
        candle.refresh_from_db()
        self.assertEqual(list(candle.get_candle_data()), list(fresh.get_candle_data()))

    def test_callback_repairs_saved_history_before_a_later_append_gap(self):
        for window in ("1min", "5min"):
            with self.subTest(window=window):
                symbol, candle = self.model(TimeBasedCandle, window=window)
                symbol.api_symbol = f"gap-{window}"
                symbol.save(update_fields=["api_symbol"])
                for minute in range(3):
                    at = DAY + minute * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + minute], start=at))
                collect_derived(candle, DAY, DAY + 3 * MINUTE)
                at = DAY + MINUTE
                write(symbol, at, MINUTE, ticks([444], start=at))
                at = DAY + 4 * HOUR
                write(symbol, at, MINUTE, ticks([200], start=at))
                result = aggregate_candle_data(
                    [{"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}]
                )
                self.assertTrue(result["ok"])
                candle.refresh_from_db()
                if window == "1min":
                    self.assertEqual(self.state(candle)[1][4], 444)
                else:
                    cache = CandleCache.objects.filter(candle=candle).latest(
                        "timestamp"
                    )
                    self.assertEqual(cache.json_data["next"]["high"], 444)
                for minute in (3, 4):
                    at = DAY + minute * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + minute], start=at))
                collect_derived(candle, DAY + 3 * MINUTE, DAY + 5 * MINUTE)
                fresh = TimeBasedCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, DAY, DAY + 5 * MINUTE)
                self.assertEqual(
                    list(candle.get_candle_data()), list(fresh.get_candle_data())
                )

    def test_trade_writes_before_fixed_series_start_do_not_replay_history(self):
        for bound in ("candle", "symbol"):
            with self.subTest(bound=bound):
                symbol, candle = self.model(TimeBasedCandle, window="1h")
                owner = candle if bound == "candle" else symbol
                owner.date_from = DAY.date()
                owner.save(update_fields=["date_from"])
                for hour in range(12):
                    at = DAY + hour * HOUR
                    write(symbol, at, HOUR, ticks([100 + hour], start=at))
                collect_derived(candle, DAY, DAY + 12 * HOUR)
                before = list(candle.get_candle_data())
                for at in (DAY - 100 * 24 * HOUR, DAY - HOUR):
                    write(symbol, at, HOUR, ticks([444], start=at))
                candle.refresh_from_db()
                with patch.object(TradeData, "get_data_frame") as read:
                    collect_derived(candle, DAY + 12 * HOUR, DAY + 13 * HOUR)
                read.assert_not_called()
                self.assertEqual(list(candle.get_candle_data()), before)
                # A partition starting on that same date still affects the series.
                write(symbol, DAY, HOUR, ticks([500]))
                candle.refresh_from_db()
                collect_derived(candle, DAY + 12 * HOUR, DAY + 13 * HOUR)
                self.assertEqual(self.state(candle)[0][4], 500)

        for kind, config in (
            (ConstantCandle, {"target_value": 3}),
            (
                AdaptiveCandle,
                {"moving_average_number_of_days": 1, "target_candles_per_day": 1},
            ),
        ):
            with self.subTest(kind=kind.__name__):
                symbol, candle = self.model(kind, sample_type="notional", **config)
                candle.date_from = DAY.date()
                candle.save(update_fields=["date_from"])
                day = 24 * HOUR
                write(symbol, DAY - day, day, ticks([50], start=DAY - day))
                for i in range(6):
                    at = DAY + i * day
                    write(symbol, at, day, ticks([100 + i], start=at))
                collect_derived(candle, DAY, DAY + 6 * day)
                before = self.state(candle)
                old = DAY - 100 * day
                write(symbol, old, day, ticks([999], start=old))
                candle.refresh_from_db()
                with patch.object(TradeData, "get_data_frame") as read:
                    collect_derived(candle, DAY + 6 * day, DAY + 7 * day)
                read.assert_not_called()
                self.assertEqual(self.state(candle), before)

    def test_earlier_history_can_enable_a_skipped_adaptive_day(self):
        day = 24 * HOUR
        for skipped in (0, 1):
            with self.subTest(skipped=skipped):
                symbol = self.get_symbol(api_symbol=f"skipped-{skipped}")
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
                eligible = DAY + skipped * day
                warmup = eligible - day
                for hour in range(1, 24):
                    at = warmup + hour * HOUR
                    write(symbol, at, HOUR, ticks([100], start=at))
                for i in range(2):
                    at = eligible + i * day
                    write(symbol, at, day, ticks([100] * 24, start=at))
                self.callback(symbol, eligible + 2 * day)
                self.assertEqual(len(self.state(candle)), 24)
                at = DAY - 40 * day
                write(symbol, at, HOUR, ticks([100], start=at))
                candle.refresh_from_db()
                self.assertFalse(self.state(candle))
                self.callback(symbol, eligible + 2 * day)
                fresh = AdaptiveCandle.objects.create(
                    symbol=symbol, date_from=DAY.date(), json_data=candle.json_data
                )
                fresh.candles(DAY, eligible + 2 * day, max_gap=MAX_CALLBACK_CANDLE_GAP)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(len(self.state(candle)), 48)

    def test_deployed_adaptive_cache_preserves_skipped_days_through_compaction(self):
        day = 24 * HOUR
        for configured, compact, retry in (
            (True, None, None),
            (True, "before", None),
            (True, "after", None),
            (False, None, None),
            (False, "after", None),
            (True, None, "before"),
            (True, None, "after"),
            (False, "before", "before"),
            (False, "after", "after"),
        ):
            with self.subTest(configured=configured, compact=compact, retry=retry):
                symbol = self.get_symbol(
                    api_symbol=f"legacy-{configured}-{compact}-{retry}"
                )
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=DAY.date() if configured else None,
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": "notional",
                        "moving_average_number_of_days": 1,
                        "target_candles_per_day": 1,
                    },
                )
                missing = DAY - day + 12 * HOUR
                for hour in range(72):
                    at = DAY - day + hour * HOUR
                    if at != missing:
                        write(symbol, at, HOUR, ticks([100], start=at))
                collect_derived(candle, DAY, DAY + 2 * day)
                self.assertEqual([row[0] for row in self.state(candle)], [DAY + day])
                for row in CandleCache.objects.filter(candle=candle):
                    # Only the running state exists in deployed d65fd8c caches.
                    row.json_data = {
                        k: v
                        for k, v in row.json_data.items()
                        if k in ("date", "target_value", "sample_value", "next")
                    }
                    row.save(update_fields=["json_data"])
                if compact == "before":
                    storage.convert_candle_cache_to_daily(candle)
                if retry == "before":
                    collect_derived(candle, DAY + day, DAY + 2 * day, retry=True)
                write(symbol, missing, HOUR, ticks([100], start=missing))
                candle.refresh_from_db()
                if compact == "after":
                    storage.convert_candle_cache_to_daily(candle)
                if retry == "after":
                    collect_derived(candle, DAY + day, DAY + 2 * day, retry=True)
                self.callback(symbol, DAY + 2 * day)
                candle.refresh_from_db()
                self.assertEqual(
                    [row[0] for row in self.state(candle)], [DAY, DAY + day]
                )

    def test_adaptive_regeneration_resumes_after_a_missing_partition(self):
        day = 24 * HOUR
        for retry in (False, True):
            with self.subTest(retry=retry):
                symbol = self.get_symbol(api_symbol=f"disconnected-{retry}")
                start = DAY - 3 * day
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=start.date(),
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": "notional",
                        "moving_average_number_of_days": 1,
                        "target_candles_per_day": 1,
                    },
                )
                for at in (DAY, DAY + day):
                    write(symbol, at, day, ticks([100] * 24, start=at))
                collect_derived(candle, start, DAY + 2 * day)
                for at in (start - day, start):
                    write(symbol, at, day, ticks([100] * 24, start=at))
                self.assertFalse(self.state(candle))
                if retry:
                    with self.assertRaisesRegex(ValueError, "before all requested"):
                        collect_derived(candle, start, DAY + 2 * day, retry=True)
                    self.assertFalse(self.state(candle))
                else:
                    collect_derived(candle, start, DAY + 2 * day)
                    self.assertEqual([row[0] for row in self.state(candle)], [start])
                for at in (start + day, start + 2 * day):
                    write(symbol, at, day, ticks([100] * 24, start=at))
                collect_derived(candle, start, DAY + 2 * day)
                candle.refresh_from_db()
                self.assertEqual(
                    [row[0] for row in self.state(candle)],
                    [start + i * day for i in range(5)],
                )

    def test_legacy_adaptive_repair_does_not_traverse_an_uncollected_prefix(self):
        day = 24 * HOUR
        for gap in (False, True):
            with self.subTest(gap=gap):
                symbol = self.get_symbol(api_symbol=f"legacy-prefix-{gap}")
                old = DAY - 3 * day
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=old.date(),
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": "notional",
                        "moving_average_number_of_days": 1,
                        "target_candles_per_day": 1,
                    },
                )
                for at in (old - day, old, DAY):
                    write(symbol, at, day, ticks([100] * 24, start=at))
                for number in range(1, 10):
                    at = DAY + number * day
                    if gap and number == 1:
                        for hour in range(24):
                            if hour != 12:
                                lower = at + hour * HOUR
                                write(symbol, lower, HOUR, ticks([100], start=lower))
                    else:
                        write(symbol, at, day, ticks([100] * 24, start=at))
                candle.candles(
                    DAY + day, DAY + 9 * day, max_gap=MAX_CALLBACK_CANDLE_GAP
                )
                for row in CandleCache.objects.filter(candle=candle):
                    row.json_data = {
                        k: v
                        for k, v in row.json_data.items()
                        if k in ("date", "target_value", "sample_value", "next")
                    }
                    row.save(update_fields=["json_data"])
                before = self.state(candle)
                write(symbol, old, day, ticks([999] * 24, start=old))
                candle.refresh_from_db()
                with patch(
                    "quant_tick.models.base.pd.read_parquet", wraps=pd.read_parquet
                ) as reads:
                    collect_derived(candle, DAY + 9 * day, DAY + 10 * day)
                self.assertEqual(reads.call_count, 1)
                self.assertEqual(self.state(candle)[: len(before)], before)
                self.assertEqual(len(self.state(candle)), len(before) + 1)

    def test_explicit_legacy_retry_preserves_its_requested_start(self):
        day = 24 * HOUR
        start = DAY - 3 * day
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        candle.date_from = start.date()
        candle.save(update_fields=["date_from"])
        for at in (start - day, start, DAY, DAY + day):
            write(symbol, at, day, ticks([100] * 24, start=at))
        collect_derived(candle, DAY + day, DAY + 2 * day)
        for row in CandleCache.objects.filter(candle=candle):
            row.json_data = {
                k: v
                for k, v in row.json_data.items()
                if k in ("date", "target_value", "sample_value", "next")
            }
            row.save(update_fields=["json_data"])
        write(symbol, DAY + day, day, ticks([200] * 24, start=DAY + day))
        collect_derived(candle, start, start + day, retry=True)
        self.assertEqual([row[0] for row in self.state(candle)], [start])
        for at in (start + day, start + 2 * day):
            write(symbol, at, day, ticks([100] * 24, start=at))
        collect_derived(candle, start + day, DAY + 2 * day)
        candle.refresh_from_db()
        self.assertEqual(
            [row[0] for row in self.state(candle)], [start + i * day for i in range(5)]
        )

    def test_recent_legacy_retry_uses_the_repairable_prefix(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=24,
            cache_reset=1440,
        )
        candle.date_from = (DAY - 8 * day).date()
        candle.save(update_fields=["date_from"])
        for hour in range(1, 24):
            at = DAY + hour * HOUR
            write(symbol, at, HOUR, ticks([100], start=at))
        for i in (1, 2):
            at = DAY + i * day
            write(symbol, at, day, ticks([100 + i], start=at))
        candle.candles(DAY + day, DAY + 3 * day, max_gap=MAX_CALLBACK_CANDLE_GAP)
        self.assertEqual(len(self.state(candle)), 1)
        cache = CandleCache.objects.get(candle=candle)
        # State saved by the deployed d65fd8c for these inputs.
        cache.json_data = {
            "date": (DAY + 2 * day).date(),
            "target_value": Decimal(1) / 24,
            "sample_value": 0,
        }
        cache.save(update_fields=["json_data"])
        old = DAY - 40 * day
        write(symbol, old, HOUR, ticks([75], start=old))
        candle.candles(
            DAY + 2 * day, DAY + 3 * day, retry=True, max_gap=MAX_CALLBACK_CANDLE_GAP
        )
        candle.refresh_from_db()
        fresh = AdaptiveCandle.objects.create(
            symbol=symbol,
            date_from=candle.date_from,
            json_data=candle.json_data,
        )
        fresh.candles(DAY + day, DAY + 3 * day, max_gap=MAX_CALLBACK_CANDLE_GAP)
        self.assertEqual(self.state(candle), self.state(fresh))
        self.assertEqual(len(self.state(candle)), 2)

    def test_verified_quiet_warmup_repairs_match_fresh_strict_and_callback_runs(self):
        day = 24 * HOUR
        for callback, days in ((False, 3), (True, 3), (True, 2)):
            with self.subTest(callback=callback, days=days):
                symbol, candle = self.model(
                    AdaptiveCandle,
                    sample_type="notional",
                    moving_average_number_of_days=1,
                    target_candles_per_day=24,
                    cache_reset=1440,
                )
                candle.date_from = (DAY + day).date()
                candle.save(update_fields=["date_from"])
                for i in range(0 if callback else 1, days):
                    at = DAY + i * day
                    write(symbol, at, day, ticks([100 + i], start=at))
                gap = MAX_CALLBACK_CANDLE_GAP if callback else pd.Timedelta(0)
                candle.candles(DAY + day, DAY + days * day, max_gap=gap)
                if not callback:
                    cache = CandleCache.objects.get(candle=candle)
                    # The deployed d65fd8c checkpoint lacks a history bound.
                    cache.json_data = {
                        "date": (DAY + 2 * day).date(),
                        "sample_value": 0,
                        "target_value": Decimal(1) / 24,
                    }
                    cache.save(update_fields=["json_data"])
                empty = ticks([100]).iloc[:0]
                reference = pd.DataFrame(
                    {"notional": 0, "volume": 0, "trades": 0},
                    index=pd.date_range(
                        DAY, periods=1440, freq="min", name="timestamp"
                    ),
                )
                (quiet,) = TradeData.write(
                    symbol, DAY, DAY + day, reference, raw_trades=empty
                )
                self.assertTrue(quiet.ok)
                candle.refresh_from_db()
                candle.candles(DAY + day, DAY + days * day, max_gap=gap)
                fresh = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=candle.date_from,
                    json_data=candle.json_data,
                )
                fresh.candles(DAY + day, DAY + days * day, max_gap=gap)
                candle.refresh_from_db()
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(len(self.state(candle)), days - 2)
                # A preceding quiet callback must not change command output.
                collect_derived(candle, DAY + day, DAY + days * day)
                self.assertEqual(self.state(candle), self.state(fresh))

                # Retracting the last candle must retain processed coverage so
                # restoring its warmup still triggers the ordinary repair path.
                self.assertTrue(CandleCache.objects.filter(candle=candle).exists())
                write(symbol, DAY, day, ticks([120], start=DAY))
                at = DAY + days * day
                write(symbol, at, day, ticks([105], start=at))
                candle.refresh_from_db()
                candle.candles(at, at + day, max_gap=gap)
                fresh.candles(DAY + day, at + day, retry=True, max_gap=gap)
                self.assertEqual(self.state(candle), self.state(fresh))

    def test_unverified_sources_allow_adaptive_repairs_and_appends(self):
        day = 24 * HOUR
        cases = (
            (False, 1, 0, 0, False),
            (True, 1, 0, 0, None),
            (False, 7, 0, 2, False),
            (True, 7, 0, 2, None),
            (True, 7, 7, 0, False),
            (False, 7, 7, 2, False),
            (True, 7, 7, 2, None),
        )
        for callback, days, offset, count, verified in cases:
            with (
                self.subTest(case=(callback, days, offset, count, verified)),
                transaction.atomic(),
            ):
                symbol, candle = self.model(
                    AdaptiveCandle,
                    sample_type="notional",
                    moving_average_number_of_days=days,
                    target_candles_per_day=2,
                    cache_reset=1440,
                )
                for i in range(days + 2):
                    at = DAY + i * day
                    write(symbol, at, day, ticks([100 + i] * 8, start=at))
                start, end = DAY + days * day, DAY + (days + 2) * day
                if offset == days:
                    end -= day
                candle.candles(start, end, max_gap=MAX_CALLBACK_CANDLE_GAP)
                at = DAY + offset * day
                reference = pd.DataFrame(
                    {"notional": 0, "volume": 0, "trades": 0},
                    index=pd.date_range(at, periods=1440, freq="min", name="timestamp"),
                )
                if verified is False:
                    reference.loc[at] = [8, 800, 8]
                else:
                    reference = reference.iloc[:0]
                (source,) = TradeData.write(
                    symbol,
                    at,
                    at + day,
                    reference,
                    raw_trades=ticks([100] * 8, start=at).iloc[:count],
                )
                self.assertIs(source.ok, verified)
                candle.refresh_from_db()

                def collect(until, callback=callback, candle=candle, start=start):
                    if callback:
                        self.callback(candle.symbol, until)
                        state = TaskState.objects.get()
                        self.assertEqual(state.recent_error_count, 0)
                        self.assertIsNone(state.next_fetch_at)
                    else:
                        collect_derived(candle, start, until)

                collect(end)
                candle.refresh_from_db()
                fresh = AdaptiveCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, start, end)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertTrue(CandleCache.objects.filter(candle=candle).exists())

                write(symbol, end, day, ticks([200] * 8, start=end))
                collect(end + day)
                self.assertTrue(
                    CandleData.objects.filter(
                        candle=candle, timestamp__gte=end
                    ).exists()
                )
                source.refresh_from_db()
                self.assertIs(source.ok, verified)

                # A later verified trade retry must rebuild the best-effort output.
                write(symbol, at, day, ticks([100] * 4, start=at))
                candle.refresh_from_db()
                collect(end + day)
                collect_derived(fresh, start, end + day, retry=True)
                candle.refresh_from_db()
                self.assertEqual(self.state(candle), self.state(fresh))
                transaction.set_rollback(True)

    def test_unverified_fixed_and_constant_repairs_do_not_back_off_callbacks(self):
        for cls, config in (
            (TimeBasedCandle, {"window": "1min"}),
            (ConstantCandle, {"sample_type": "notional", "target_value": 2}),
        ):
            for verified in (False, None):
                with self.subTest(cls=cls, verified=verified), transaction.atomic():
                    symbol, candle = self.model(cls, **config)
                    for i in range(3):
                        at = DAY + i * MINUTE
                        write(symbol, at, MINUTE, ticks([100], start=at))
                    self.callback(symbol, DAY + 3 * MINUTE)
                    at = DAY + MINUTE
                    reference = pd.DataFrame(
                        {"notional": [2], "volume": [300], "trades": [2]},
                        index=pd.DatetimeIndex([at], name="timestamp"),
                    )
                    if verified is None:
                        reference = reference.iloc[:0]
                    (source,) = TradeData.write(
                        symbol,
                        at,
                        at + MINUTE,
                        reference,
                        raw_trades=ticks([150], start=at),
                    )
                    self.assertIs(source.ok, verified)
                    last = DAY + 3 * MINUTE
                    write(symbol, last, MINUTE, ticks([200], start=last))
                    self.callback(symbol, DAY + 4 * MINUTE)
                    candle.refresh_from_db()
                    state = TaskState.objects.get()
                    self.assertEqual(state.recent_error_count, 0)
                    self.assertIsNone(state.next_fetch_at)
                    rows = self.state(candle)
                    self.assertEqual(sum(row[1] for row in rows), 4)
                    self.assertEqual(rows[-1][-1], 200)
                    fresh = cls.objects.create(
                        symbol=symbol, json_data=candle.json_data
                    )
                    collect_derived(fresh, DAY, DAY + 4 * MINUTE)
                    self.assertEqual(rows, self.state(fresh))
                    source.refresh_from_db()
                    self.assertIs(source.ok, verified)
                    transaction.set_rollback(True)

    def test_unrelated_skipped_warmup_does_not_block_a_later_strict_correction(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=24,
        )
        candle.date_from = (DAY + day).date()
        candle.save(update_fields=["date_from"])
        write(symbol, DAY - day, day, ticks([90], start=DAY - day))
        for hour in range(1, 24):
            at = DAY + hour * HOUR
            write(symbol, at, HOUR, ticks([100], start=at))
        for i in range(1, 4):
            at = DAY + i * day
            write(symbol, at, day, ticks([100 + i], start=at))
        collect_derived(candle, DAY + day, DAY + 4 * day)
        write(symbol, DAY + 3 * day, day, ticks([203], start=DAY + 3 * day))
        collect_derived(candle, DAY + day, DAY + 4 * day, retry=True)
        fresh = AdaptiveCandle.objects.create(
            symbol=symbol, date_from=candle.date_from, json_data=candle.json_data
        )
        collect_derived(fresh, DAY + day, DAY + 4 * day)
        candle.refresh_from_db()
        self.assertEqual(self.state(candle), self.state(fresh))
        self.assertEqual(
            list(
                CandleData.objects.filter(candle=candle).values_list("close", flat=True)
            ),
            [102, 203],
        )

    def test_irrelevant_legacy_write_does_not_scan_partition_history(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])
        write(symbol, DAY - 40 * day, HOUR, ticks([100], start=DAY - 40 * day))
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=symbol,
                    timestamp=DAY - i * HOUR,
                    frequency=60,
                    ok=True,
                    json_data={"candle": {"notional": Decimal(1)}},
                )
                for i in range(1, 242)
            ]
        )
        write(symbol, DAY, day, ticks([100] * 24))
        collect_derived(candle, DAY, DAY + day)
        for row in CandleCache.objects.filter(candle=candle):
            row.json_data = {
                k: v
                for k, v in row.json_data.items()
                if k in ("date", "target_value", "sample_value", "next")
            }
            row.save(update_fields=["json_data"])
        with patch.object(
            TradeDataQuerySet,
            "connected_start",
            autospec=True,
            side_effect=TradeDataQuerySet.connected_start,
        ) as scan:
            at = DAY - 39 * day
            write(symbol, at, HOUR, ticks([100], start=at))
        scan.assert_not_called()
        candle.refresh_from_db()

    def test_older_insert_only_rebuilds_newly_usable_adaptive_warmup(self):
        day = 24 * HOUR
        for first_hour, quiet, failed in (
            (0, False, False),
            (12, False, False),
            (24, False, False),
            (1, True, False),
            (1, False, True),
        ):
            with self.subTest(first_hour=first_hour, quiet=quiet, failed=failed):
                symbol = self.get_symbol(api_symbol=f"warmup-{first_hour}-{quiet}")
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
                if first_hour == 0:
                    at = DAY - day + 30 * MINUTE
                    write(symbol, at, MINUTE, ticks([100], start=at))
                for hour in range(max(first_hour, 1), 48):
                    if hour != 36 and not (first_hour == 0 and hour in (12, 13)):
                        at = DAY - day + hour * HOUR
                        frame = ticks([100], start=at)
                        if quiet and hour < 24:
                            frame = frame.iloc[:0]
                        if failed and hour == 3:
                            reference = pd.DataFrame(
                                {"notional": [8], "volume": [800], "trades": [8]},
                                index=pd.DatetimeIndex([at], name="timestamp"),
                            )
                            (part,) = TradeData.write(
                                symbol, at, at + HOUR, reference, raw_trades=frame
                            )
                            self.assertIs(part.ok, False)
                        else:
                            write(symbol, at, HOUR, frame)
                for at in (DAY + day, DAY + 2 * day):
                    write(symbol, at, day, ticks([100] * 24, start=at))
                self.callback(symbol, DAY + 2 * day)
                before = self.state(candle)
                self.assertTrue(before)
                old = DAY - 40 * day
                write(symbol, old, HOUR, ticks([50], start=old))
                candle.refresh_from_db()
                if failed:
                    self.callback(symbol, DAY + 3 * day)
                    self.assertTrue(
                        CandleData.objects.filter(
                            candle=candle, timestamp__lt=before[0][0]
                        ).exists()
                    )
                collect_derived(candle, DAY + 2 * day, DAY + 3 * day)
                if not failed:
                    self.assertEqual(self.state(candle)[: len(before)], before)
                self.assertGreater(len(self.state(candle)), len(before))
                last = CandleCache.objects.filter(candle=candle).latest("timestamp")
                self.assertEqual(
                    last.timestamp + last.frequency * MINUTE, DAY + 3 * day
                )

    def test_daily_adaptive_average_is_loaded_once_for_minute_partitions(self):
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=7,
            target_candles_per_day=24,
        )
        target = DAY + 7 * 24 * HOUR
        for i in range(168):
            at = DAY + i * HOUR
            write(symbol, at, HOUR, ticks([100], start=at))
        for i in range(30):
            at = target + i * MINUTE
            write(symbol, at, MINUTE, ticks([101], start=at))
        loaded = []
        read = ValuesIterable.__iter__

        def count(iterator):
            queryset = iterator.queryset
            if queryset.model is TradeData and tuple(queryset.query.values_select) == (
                "pk",
                "timestamp",
                "frequency",
                "json_data",
            ):
                rows = list(read(iterator))
                loaded.append(len(rows))
                yield from rows
            else:
                yield from read(iterator)

        with patch.object(ValuesIterable, "__iter__", count):
            collect_derived(candle, target, target + 30 * MINUTE)
        self.assertEqual(loaded, [168])
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 30)

    def test_replacing_pre_warmup_history_does_not_rebuild_adaptive_candles(self):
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
        old = DAY - 40 * day
        write(symbol, old, HOUR, ticks([50], start=old))
        for hour in range(1, 24):
            at = DAY - day + hour * HOUR
            write(symbol, at, HOUR, ticks([100], start=at))
        for hour in range(24):
            if hour != 12:
                at = DAY + hour * HOUR
                write(symbol, at, HOUR, ticks([100], start=at))
        for at in (DAY + day, DAY + 2 * day):
            write(symbol, at, day, ticks([100] * 24, start=at))
        self.callback(symbol, DAY + 2 * day)
        before = self.state(candle)
        write(symbol, old, HOUR, ticks([999], start=old))
        candle.refresh_from_db()
        collect_derived(candle, DAY + 2 * day, DAY + 3 * day)
        self.assertEqual(self.state(candle)[: len(before)], before)
        self.assertGreater(len(self.state(candle)), len(before))
        last = CandleCache.objects.filter(candle=candle).latest("timestamp")
        self.assertEqual(last.timestamp + last.frequency * MINUTE, DAY + 3 * day)

    def test_distinct_adaptive_warmups_share_invalidation_queries(self):
        day = 24 * HOUR
        symbol = self.get_symbol()
        config = {
            "source_data": FileData.RAW,
            "sample_type": "notional",
            "moving_average_number_of_days": 1,
            "target_candles_per_day": 1,
        }
        write(symbol, DAY - 40 * day, day, ticks([100] * 24, start=DAY - 40 * day))
        counts = []
        days = 0
        for size in (1, 31):
            for _ in range(size):
                days += 1
                candle = AdaptiveCandle.objects.create(
                    symbol=symbol,
                    date_from=DAY.date(),
                    json_data=dict(config, moving_average_number_of_days=days),
                )
                CandleCache.objects.create(
                    candle=candle,
                    timestamp=DAY,
                    frequency=1440,
                    json_data={
                        "date": DAY.date(),
                        "history_from": DAY,
                        "target_value": 1,
                        "sample_value": 0,
                    },
                )
            old = DAY - (80 + size) * day
            with CaptureQueriesContext(connection) as captured:
                write(symbol, old, HOUR, ticks([100], start=old))
            counts.append(len(captured))
        self.assertLessEqual(counts[1], counts[0] + 1)

    def test_adaptive_callback_reads_its_history_anchor_once(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        write(symbol, DAY - day, day, ticks([100], start=DAY - day))
        for minute in range(60):
            at = DAY + minute * MINUTE
            write(symbol, at, MINUTE, ticks([100], start=at))
        with CaptureQueriesContext(connection) as captured:
            self.callback(symbol, DAY + HOUR)
        # Check the read shape, not SQLite's representation of field ordering.
        first_reads = [
            q["sql"]
            for q in captured
            if 'FROM "quant_tick_trade_data"' in q["sql"] and " ASC LIMIT 1" in q["sql"]
        ]
        self.assertEqual(len(first_reads), 1)
        self.assertEqual(len(self.state(candle)), 60)

    def test_adaptive_warmup_before_configured_start_still_invalidates(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        candle.date_from = DAY.date()
        candle.save(update_fields=["date_from"])
        write(symbol, DAY - day, day, ticks([100], start=DAY - day))
        write(symbol, DAY, day, ticks([100, 110]))
        collect_derived(candle, DAY, DAY + day)
        self.assertEqual(len(self.state(candle)), 2)
        write(symbol, DAY - day, day, ticks([100, 110], start=DAY - day))
        candle.refresh_from_db()
        collect_derived(candle, DAY, DAY + day)
        candle.refresh_from_db()
        self.assertEqual(len(self.state(candle)), 1)

    def test_configured_start_sets_the_initial_fixed_window(self):
        for bound in ("candle", "symbol"):
            with self.subTest(bound=bound):
                sym, candle = self.model(TimeBasedCandle, window="4h")
                owner = candle if bound == "candle" else sym
                owner.date_from = DAY.date()
                owner.save(update_fields=["date_from"])
                write(
                    sym,
                    DAY,
                    24 * HOUR,
                    ticks([100, 110, 120], offsets=[600, 4200, 15000]),
                )
                collect_derived(candle, DAY - HOUR, DAY + 8 * HOUR)
                result = self.state(candle)
                self.assertEqual([row[0] for row in result], [DAY, DAY + 4 * HOUR])
                collect_derived(candle, DAY, DAY + 8 * HOUR, retry=True)
                self.assertEqual(self.state(candle), result)

    def test_daily_summary_cannot_span_a_shifted_candle_close(self):
        sym, candle = self.model(
            TimeBasedCandle,
            window="1d",
            min_volume_exponent=1,
            min_notional_exponent=1,
        )
        for hour in range(72):
            at = DAY + hour * HOUR
            frame = ticks([100 + hour], start=at, offsets=[300])
            frame["uid"] = str(hour)
            write(sym, at, HOUR, frame)
        collect_derived(candle, DAY + HOUR, DAY + 49 * HOUR)
        expected = list(candle.get_candle_data())
        self.assertEqual([row["ticks"] for row in expected], [24, 24])
        storage.convert_trade_data_to_daily(sym, DAY, DAY + 72 * HOUR)
        self.assertEqual(TradeData.objects.filter(symbol=sym).count(), 3)
        collect_derived(candle, DAY + HOUR, DAY + 49 * HOUR, retry=True)
        self.assertEqual(list(candle.get_candle_data()), expected)

    def test_retry_before_first_checkpoint_extends_the_existing_phase(self):
        sym, candle = self.model(TimeBasedCandle, window="4h")
        write(
            sym,
            DAY - 24 * HOUR,
            24 * HOUR,
            ticks([50], start=DAY - 24 * HOUR, offsets=[21 * 3600 + 1800]),
        )
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks([90, 100, 150, 900], offsets=[900, 4500, 16200, 34200]),
        )
        collect_derived(candle, DAY + HOUR, DAY + 13 * HOUR)
        collect_derived(candle, DAY + 30 * MINUTE, DAY + 6 * HOUR, retry=True)
        repaired = list(candle.get_candle_data())
        self.assertEqual(
            [row["timestamp"] for row in repaired],
            [DAY - 3 * HOUR, DAY + HOUR, DAY + 9 * HOUR],
        )
        collect_derived(candle, DAY - 3 * HOUR, DAY + 13 * HOUR, retry=True)
        self.assertEqual(list(candle.get_candle_data()), repaired)

    def test_tolerated_gap_at_fixed_boundary_preserves_the_schedule(self):
        sym, candle = self.model(TimeBasedCandle, window="5min")
        for minute in [*range(5), *range(6, 15)]:
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([100 + minute], start=at))
        candle.candles(DAY, DAY + 15 * MINUTE, max_gap=MINUTE)
        result = list(candle.get_candle_data())
        self.assertEqual([row["ticks"] for row in result], [5, 4, 5])
        self.assertEqual(
            [row["timestamp"] for row in result],
            [DAY, DAY + 5 * MINUTE, DAY + 10 * MINUTE],
        )
        at = DAY + 5 * MINUTE
        (quiet,) = TradeData.write(
            sym,
            at,
            at + MINUTE,
            pd.DataFrame([{"timestamp": at, "notional": 0, "volume": 0, "trades": 0}]),
            raw_trades=ticks([0], start=at).iloc[:0],
        )
        self.assertIs(quiet.ok, True)
        collect_derived(candle, DAY, DAY + 15 * MINUTE, retry=True)
        self.assertEqual(list(candle.get_candle_data()), result)

    def test_legacy_fixed_pending_window_is_independent_of_request_start(self):
        sym, candle = self.model(TimeBasedCandle, window="2h")
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks([100, 200, 300, 400], offsets=[300, 3900, 7500, 11100]),
        )
        collect_derived(candle, DAY, DAY + 3 * HOUR)
        cache = CandleCache.objects.get(candle=candle)
        cache.json_data.pop("sources", None)
        cache.json_data["next"].pop("varianceOpen", None)
        cache.json_data["next"].pop("varianceClose", None)
        cache.save(update_fields=["json_data"])
        collect_derived(candle, DAY, DAY + 4 * HOUR)
        result = list(candle.get_candle_data())
        self.assertEqual([row["ticks"] for row in result], [2, 2])
        collect_derived(candle, DAY, DAY + 4 * HOUR, retry=True)
        self.assertEqual(list(candle.get_candle_data()), result)

    def test_legacy_threshold_replays_candles_sharing_a_partition(self):
        sym, candle = self.model(ConstantCandle, sample_type="notional", target_value=3)
        for minute, prices in enumerate(([10, 20], [30, 40, 50, 60], [70, 80, 90])):
            at = DAY + minute * MINUTE
            write(
                sym,
                at,
                MINUTE,
                ticks(prices, start=at, offsets=range(1, len(prices) + 1)),
            )
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        cache = CandleCache.objects.get(candle=candle, timestamp=DAY + MINUTE)
        cache.json_data = {"sample_value": 0}
        cache.save(update_fields=["json_data"])
        collect_derived(candle, DAY + 2 * MINUTE, DAY + 3 * MINUTE)
        result = list(candle.get_candle_data())
        self.assertEqual([row["ticks"] for row in result], [3, 3, 3])
        first = CandleCache.objects.get(candle=candle, timestamp=DAY)
        first.json_data.pop("sources", None)
        first.json_data["next"].pop("varianceOpen", None)
        first.json_data["next"].pop("varianceClose", None)
        first.save(update_fields=["json_data"])
        collect_derived(candle, DAY + MINUTE, DAY + 3 * MINUTE, retry=True)
        self.assertEqual(list(candle.get_candle_data()), result)
        collect_derived(candle, DAY, DAY + 3 * MINUTE, retry=True)
        self.assertEqual(list(candle.get_candle_data()), result)

    def test_legacy_threshold_replay_starts_at_its_reset(self):
        sym, candle = self.model(
            ConstantCandle, sample_type="notional", target_value=3, cache_reset="day"
        )
        midnight = DAY + 24 * HOUR
        for minute, prices in (
            (-3, [30, 40, 50]),
            (-1, [60]),
            (0, [11, 12, 13, 14]),
            (1, [15, 16]),
        ):
            at = midnight + minute * MINUTE
            write(
                sym,
                at,
                MINUTE,
                ticks(prices, start=at, offsets=range(1, len(prices) + 1)),
            )
        candle.candles(midnight - 3 * MINUTE, midnight + MINUTE, max_gap=MINUTE)
        cache = CandleCache.objects.get(candle=candle, timestamp=midnight)
        cache.json_data.pop("sources", None)
        cache.json_data["next"].pop("varianceOpen", None)
        cache.json_data["next"].pop("varianceClose", None)
        cache.save(update_fields=["json_data"])
        collect_derived(candle, midnight + MINUTE, midnight + 2 * MINUTE)
        result = self.state(candle)
        self.assertEqual([row[1] for row in result], [3, 1, 3, 3])
        fresh = ConstantCandle.objects.create(symbol=sym, json_data=candle.json_data)
        fresh.candles(midnight - 3 * MINUTE, midnight + 2 * MINUTE, max_gap=MINUTE)
        self.assertEqual(self.state(fresh), result)

    def test_recovered_threshold_keeps_its_tolerated_gap(self):
        sym, candle = self.model(ConstantCandle, sample_type="notional", target_value=4)
        for minute, price in ((0, 100), (2, 300), (3, 400)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at, offsets=[1]))
        candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MINUTE)
        cache = CandleCache.objects.get(candle=candle, timestamp=DAY + 2 * MINUTE)
        cache.json_data.pop("sources", None)
        cache.json_data["next"].pop("varianceOpen", None)
        cache.json_data["next"].pop("varianceClose", None)
        cache.save(update_fields=["json_data"])
        candle.candles(DAY + 3 * MINUTE, DAY + 4 * MINUTE, max_gap=MINUTE)
        for minute, price in ((1, 200), (4, 500)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at, offsets=[1]))
        collect_derived(candle, DAY + 4 * MINUTE, DAY + 5 * MINUTE)
        self.assertEqual(self.state(candle)[0][1:], (4, 100, 400, 400))

    def test_legacy_threshold_rechecks_quiet_partitions_before_first_candle(self):
        sym, candle = self.model(ConstantCandle, sample_type="notional", target_value=3)
        write(sym, DAY, MINUTE, ticks([0]).iloc[:0])
        write(sym, DAY + MINUTE, MINUTE, ticks([10, 20, 30], start=DAY + MINUTE))
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        cache = CandleCache.objects.get(candle=candle, timestamp=DAY + MINUTE)
        cache.json_data = {"sample_value": 0}
        cache.save(update_fields=["json_data"])
        write(sym, DAY, MINUTE, ticks([500], offsets=[30]))
        write(sym, DAY + 2 * MINUTE, MINUTE, ticks([40, 50], start=DAY + 2 * MINUTE))
        collect_derived(candle, DAY + 2 * MINUTE, DAY + 3 * MINUTE)
        self.assertEqual(len(list(candle.get_candle_data())), 2)

    def test_older_threshold_resume_does_not_replay_completed_trades(self):
        for count in (120, 240):
            with self.subTest(candles=count):
                sym, candle = self.model(
                    ConstantCandle, sample_type="notional", target_value=3
                )
                write(
                    sym,
                    DAY,
                    24 * HOUR,
                    ticks(
                        range(100, 100 + count * 3 + 3),
                        offsets=[*range(count * 3), 3601, 3602, 3603],
                    ),
                )
                collect_derived(candle, DAY, DAY + HOUR)
                cache = CandleCache.objects.get(candle=candle)
                cache.json_data = {"sample_value": 0}
                cache.save(update_fields=["json_data"])
                counts = []
                cumsum = pd.Series.cumsum

                def measured(series, *args, counts=counts, cumsum=cumsum, **kwargs):
                    counts.append(len(series))
                    return cumsum(series, *args, **kwargs)

                with patch.object(pd.Series, "cumsum", measured):
                    collect_derived(candle, DAY + HOUR, DAY + 2 * HOUR)
                self.assertEqual(sum(counts), 0)
                self.assertEqual(
                    CandleData.objects.filter(candle=candle).count(), count + 1
                )

    def test_clipped_retry_retains_daily_checkpoint_and_next_day_progress(self):
        sym, c = self.model(TimeBasedCandle, window="1h")
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks(range(100, 124), offsets=[3600 * i + 300 for i in range(24)]),
        )
        collect_derived(c, DAY, DAY + 24 * HOUR)
        original = self.state(c)
        self.assertEqual(len(original), 24)
        collect_derived(c, DAY + 30 * MINUTE, DAY + 90 * MINUTE, retry=True)
        self.assertEqual(self.state(c), original)
        latest = CandleCache.objects.filter(candle=c).latest("timestamp")
        self.assertEqual(latest.timestamp + latest.frequency * MINUTE, DAY + 24 * HOUR)
        write(sym, DAY + 24 * HOUR, HOUR, ticks([800], start=DAY + 24 * HOUR))
        collect_derived(c, DAY + 24 * HOUR, DAY + 25 * HOUR)
        result = self.state(c)
        self.assertEqual(len(result), 25)
        collect_derived(c, DAY, DAY + 25 * HOUR, retry=True)
        self.assertEqual(self.state(c), result)

    def test_replaced_partial_input_discards_its_old_running_totals(self):
        sym, c = self.model(TimeBasedCandle, window="2h")
        prior = write(sym, DAY, HOUR, ticks([100, 500], offsets=[180, 2580]))
        collect_derived(c, DAY, DAY + HOUR)
        saved = list(CandleCache.objects.filter(candle=c).values())
        self.assertEqual(saved[0]["json_data"]["next"]["high"], 500)
        prior.delete()
        for minute in range(30):
            at = DAY + minute * MINUTE
            frame = ticks([100], start=at)
            write(sym, at, MINUTE, frame if minute == 3 else frame.iloc[:0])
        collect_derived(c, DAY, DAY + HOUR, retry=True)
        latest = CandleCache.objects.filter(candle=c).latest("timestamp")
        self.assertEqual(
            latest.timestamp + latest.frequency * MINUTE, DAY + 30 * MINUTE
        )
        self.assertEqual(latest.json_data["next"]["high"], 100)
        self.assertFalse(CandleData.objects.filter(candle=c).exists())

    def test_clipped_four_hour_retry_keeps_the_empty_windows_opening(self):
        for late_trade in (False, True):
            with self.subTest(late_trade=late_trade):
                sym, c = self.model(TimeBasedCandle, window="4h")
                prices = [900] if late_trade else [500, 900]
                offsets = (
                    [8 * 3600 + 600] if late_trade else [4 * 3600 + 600, 8 * 3600 + 600]
                )
                write(sym, DAY, 24 * HOUR, ticks(prices, offsets=offsets))
                collect_derived(c, DAY, DAY + 24 * HOUR)
                if late_trade:
                    write(
                        sym,
                        DAY,
                        24 * HOUR,
                        ticks([300, 900], offsets=[2 * 3600 + 600, 8 * 3600 + 600]),
                    )
                collect_derived(c, DAY + 90 * MINUTE, DAY + 210 * MINUTE, retry=True)
                result = self.state(c)
                self.assertEqual(result[0][0], DAY if late_trade else DAY + 4 * HOUR)
                if late_trade:
                    # The trade replacement invalidated the entire old tail.
                    collect_derived(c, DAY + 4 * HOUR, DAY + 24 * HOUR)
                    result = self.state(c)
                collect_derived(c, DAY, DAY + 24 * HOUR, retry=True)
                self.assertEqual(self.state(c), result)

    def test_fixed_repairs_and_legacy_resume_keep_the_series_phase(self):
        sym, candle = self.model(TimeBasedCandle, window="4h")
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks([450, 100, 200, 300, 900], offsets=[900, 4500, 8100, 11700, 36300]),
        )
        collect_derived(candle, DAY + HOUR, DAY + 2 * HOUR)
        cache = CandleCache.objects.get(candle=candle)
        cache.json_data.pop("sources", None)
        cache.json_data["next"].pop("varianceOpen", None)
        cache.json_data["next"].pop("varianceClose", None)
        cache.save(update_fields=["json_data"])
        collect_derived(candle, DAY + 2 * HOUR, DAY + 13 * HOUR)
        self.assertEqual(self.state(candle)[0][:3], (DAY + HOUR, 3, 100))
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks(
                [450, 100, 200, 300, 600, 900],
                offsets=[900, 4500, 8100, 11700, 21900, 36300],
            ),
        )
        collect_derived(
            candle,
            DAY + 6 * HOUR + 30 * MINUTE,
            DAY + 7 * HOUR + 30 * MINUTE,
            retry=True,
        )
        collect_derived(candle, DAY + 9 * HOUR, DAY + 13 * HOUR)
        repaired = self.state(candle)
        self.assertEqual(
            [row[0] for row in repaired], [DAY + hour * HOUR for hour in (1, 5, 9)]
        )
        collect_derived(candle, DAY + HOUR, DAY + 13 * HOUR, retry=True)
        self.assertEqual(self.state(candle), repaired)

    def test_second_fixed_repair_uses_the_split_checkpoints_original_phase(self):
        sym, candle = self.model(TimeBasedCandle, window="4h")
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks([10, 30, 150], offsets=[3900, 14700, 61500]),
        )
        collect_derived(candle, DAY - HOUR, DAY + 23 * HOUR)
        collect_derived(candle, DAY + 7 * HOUR, DAY + 11 * HOUR, retry=True)
        write(
            sym,
            DAY,
            24 * HOUR,
            ticks([10, 30, 80, 150], offsets=[3900, 14700, 29100, 61500]),
        )
        collect_derived(
            candle, DAY + 8 * HOUR, DAY + 8 * HOUR + 30 * MINUTE, retry=True
        )
        collect_derived(candle, DAY + 11 * HOUR, DAY + 23 * HOUR)
        repaired = self.state(candle)
        self.assertEqual(
            [row[0] for row in repaired], [DAY + hour * HOUR for hour in (-1, 3, 7, 15)]
        )
        fresh = TimeBasedCandle.objects.create(symbol=sym, json_data=candle.json_data)
        collect_derived(fresh, DAY - HOUR, DAY + 23 * HOUR)
        self.assertEqual(self.state(fresh), repaired)

    def test_repaired_prefix_rebuilds_affected_pending_windows(self):
        for pending_price in (300, 350):
            with self.subTest(pending_price=pending_price):
                sym, candle = self.model(TimeBasedCandle, window="2h")
                offsets = [300, 3900, 7500, 11100]
                write(sym, DAY, 24 * HOUR, ticks([100, 200, 300, 400], offsets=offsets))
                collect_derived(candle, DAY, DAY + 3 * HOUR)
                write(
                    sym,
                    DAY,
                    24 * HOUR,
                    ticks([550, 200, pending_price, 400], offsets=offsets),
                )
                collect_derived(
                    candle, DAY + 30 * MINUTE, DAY + 90 * MINUTE, retry=True
                )
                self.assertEqual(self.state(candle)[0][3], 550)
                collect_derived(candle, DAY + 3 * HOUR, DAY + 4 * HOUR)
                repaired = self.state(candle)
                self.assertEqual(len(repaired), 2)
                collect_derived(candle, DAY, DAY + 4 * HOUR, retry=True)
                self.assertEqual(self.state(candle), repaired)

    def test_legacy_fixed_checkpoint_rechecks_before_its_first_pending_trade(self):
        sym, c = self.model(TimeBasedCandle, window="1h")
        write(sym, DAY + MINUTE, MINUTE, ticks([100], start=DAY + MINUTE))
        collect_derived(c, DAY, DAY + 2 * MINUTE)
        cache = CandleCache.objects.get(candle=c)
        cache.json_data.pop("sources", None)
        cache.json_data["next"].pop("varianceOpen", None)
        cache.json_data["next"].pop("varianceClose", None)
        cache.save(update_fields=["json_data"])
        for minute in [0, *range(2, 60)]:
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([500 if minute == 0 else 200], start=at))
        collect_derived(c, DAY, DAY + HOUR)
        self.assertEqual(self.state(c)[0][:2], (DAY, 60))

    def test_older_fixed_checkpoint_retains_its_established_start(self):
        sym, candle = self.model(TimeBasedCandle, window="5min")
        write(sym, DAY + MINUTE, MINUTE, ticks([100], start=DAY + MINUTE))
        collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
        cache = CandleCache.objects.get(candle=candle)
        cache.json_data["next"].pop("varianceOpen", None)
        cache.json_data["next"].pop("varianceClose", None)
        cache.save(update_fields=["json_data"])
        for minute, price in ((0, 500), (2, 200), (3, 300), (4, 400), (5, 600)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at))
        collect_derived(candle, DAY, DAY + 6 * MINUTE)
        self.assertEqual(self.state(candle)[0][:3], (DAY + MINUTE, 5, 100))

    def test_legacy_threshold_checkpoint_without_pending_rechecks_consumed_tail(self):
        for prices, offsets in (
            ([10, 20, 30, 40], [1, 2, 3, 20]),
            ([500, 10, 20, 30], [0, 1, 2, 3]),
        ):
            with self.subTest(offsets=offsets):
                sym, c = self.model(
                    ConstantCandle, sample_type="notional", target_value=3
                )
                write(sym, DAY, MINUTE, ticks([10, 20, 30], offsets=[1, 2, 3]))
                collect_derived(c, DAY, DAY + MINUTE)
                cache = CandleCache.objects.get(candle=c)
                cache.json_data = {"sample_value": 0}
                cache.save(update_fields=["json_data"])
                write(sym, DAY, MINUTE, ticks(prices, offsets=offsets))
                write(sym, DAY + MINUTE, MINUTE, ticks([50, 60], start=DAY + MINUTE))
                collect_derived(c, DAY + MINUTE, DAY + 2 * MINUTE)
                self.assertEqual(len(self.state(c)), 2)

    def test_legacy_complete_threshold_uses_database_timestamp_precision(self):
        sym, candle = self.model(ConstantCandle, sample_type="notional", target_value=3)
        frame = ticks([10, 20, 30], offsets=[1, 2, 3])
        frame["timestamp"] = frame.timestamp.astype(
            "datetime64[ns, UTC]"
        ) + pd.Timedelta(nanoseconds=123)
        frame["nanoseconds"] = 123
        write(sym, DAY, MINUTE, frame)
        collect_derived(candle, DAY, DAY + MINUTE)
        saved = CandleData.objects.get(candle=candle)
        self.assertTrue(
            CandleData.objects.filter(candle=candle, timestamp=saved.timestamp).exists()
        )
        cache = CandleCache.objects.get(candle=candle)
        cache.json_data = {"sample_value": 0}
        cache.save(update_fields=["json_data"])
        write(sym, DAY + MINUTE, MINUTE, ticks([40, 50, 60], start=DAY + MINUTE))
        collect_derived(candle, DAY + MINUTE, DAY + 2 * MINUTE)
        resumed = self.state(candle)
        self.assertEqual(len(resumed), 2)
        collect_derived(candle, DAY, DAY + 2 * MINUTE, retry=True)
        self.assertEqual(self.state(candle), resumed)

    def test_quiet_completed_windows_do_not_accumulate_source_history(self):
        for window in (1, 5):
            with self.subTest(window=window):
                sym, c = self.model(TimeBasedCandle, window=f"{window}min")
                for minute in range(120):
                    at = DAY + minute * MINUTE
                    write(sym, at, MINUTE, ticks([100], start=at).iloc[:0])
                collect_derived(c, DAY, DAY + 2 * HOUR)
                caches = list(CandleCache.objects.filter(candle=c))
                self.assertEqual(len(caches), 120)
                self.assertFalse(self.state(c))
                counts = [
                    len(row.json_data.get("sources", {}).get("segments", []))
                    for row in caches
                ]
                self.assertLess(max(counts), window)
                self.assertEqual(sum(counts), 2 * sum(counts[:60]))
                sizes = [
                    len(json.dumps(row.json_data, cls=QuantTickEncoder))
                    for row in caches
                ]
                self.assertLessEqual(sum(sizes), 2 * sum(sizes[:60]) + 1000)

    def test_fixed_windows_agree_before_and_after_trade_compaction(self):
        sym = self.get_symbol(exchange=Exchange.BITFINEX, save_raw=True)
        candle = TimeBasedCandle.objects.create(
            symbol=sym, json_data={"source_data": FileData.RAW, "window": "5min"}
        )
        for minute in range(60):
            at = DAY + minute * MINUTE
            frame = ticks([100 + minute], start=at)
            frame["uid"] = str(minute)
            write(sym, at, MINUTE, frame if minute in (2, 5, 8) else frame.iloc[:0])
        collect_derived(candle, DAY, DAY + HOUR)
        result = self.state(candle)
        self.assertEqual([row[:2] for row in result], [(DAY, 1), (DAY + 5 * MINUTE, 2)])
        storage.convert_trade_data(
            sym, TradeData.objects.filter(symbol=sym), DAY, DAY + HOUR
        )
        self.assertEqual(TradeData.objects.filter(symbol=sym).count(), 1)
        collect_derived(candle, DAY, DAY + HOUR, retry=True)
        self.assertEqual(self.state(candle), result)

    def test_pending_threshold_source_prefix(self):
        for preceding_file, legacy in ((False, False), (True, False), (False, True)):
            with self.subTest(preceding_file=preceding_file, legacy=legacy):
                sym, c = self.model(
                    ConstantCandle, sample_type="notional", target_value=3
                )
                if preceding_file:
                    write(sym, DAY, MINUTE, ticks([10, 20, 30], offsets=[1, 2, 3]))
                    write(sym, DAY + MINUTE, MINUTE, ticks([40], start=DAY + MINUTE))
                    end = DAY + 2 * MINUTE
                else:
                    write(
                        sym, DAY, MINUTE, ticks([10, 20, 30, 40], offsets=[1, 2, 3, 40])
                    )
                    end = DAY + MINUTE
                collect_derived(c, DAY, end)
                if legacy:
                    cache = CandleCache.objects.get(candle=c)
                    cache.json_data.pop("sources", None)
                    cache.json_data["next"].pop("varianceOpen", None)
                    cache.json_data["next"].pop("varianceClose", None)
                    cache.save(update_fields=["json_data"])
                prices = [10, 20, 30, 35] if preceding_file else [10, 20, 30, 35, 40]
                write(
                    sym,
                    DAY,
                    MINUTE,
                    ticks(prices, offsets=[1, 2, 3, 35, 40][: len(prices)]),
                )
                write(sym, end, MINUTE, ticks([50], start=end))
                collect_derived(c, end, end + MINUTE)
                self.assertEqual(len(self.state(c)), 2)

    def test_strict_resume_checks_entire_previously_skipped_gap(self):
        sym, c = self.model(TimeBasedCandle, window="5min")
        for minute, price in ((0, 100), (3, 110)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at))
        c.candles(DAY, DAY + 4 * MINUTE, max_gap=MAX_CALLBACK_CANDLE_GAP)
        for minute, price in ((2, 350), (4, 120)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at))
        saved = list(CandleCache.objects.filter(candle=c).values())
        collect_derived(c, DAY + 4 * MINUTE, DAY + 5 * MINUTE)
        self.assertEqual(list(CandleCache.objects.filter(candle=c).values()), saved)
        c.candles(DAY, DAY + 5 * MINUTE, retry=True, max_gap=MAX_CALLBACK_CANDLE_GAP)
        self.assertEqual((self.state(c)[0][1], self.state(c)[0][3]), (4, 350))

    def test_backfill_before_first_checkpoint_uses_the_requested_start(self):
        for kind, config in (
            (TimeBasedCandle, {"window": "1min"}),
            (TimeBasedCandle, {"window": "3min"}),
            (ConstantCandle, {"sample_type": "notional", "target_value": 3}),
        ):
            for bound in ("candle", "symbol", None):
                with self.subTest(kind=kind.__name__, config=config, bound=bound):
                    symbol, candle = self.model(kind, **config)
                    symbol.api_symbol = f"first-partition-{candle.pk}"
                    symbol.save(update_fields=["api_symbol"])
                    payloads = [
                        {"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}
                    ]
                    if bound is not None:
                        owner = candle if bound == "candle" else symbol
                        owner.date_from = DAY.date()
                        owner.save(update_fields=["date_from"])
                    write(
                        symbol, DAY + MINUTE, MINUTE, ticks([110], start=DAY + MINUTE)
                    )
                    if bound is None:
                        self.assertEqual(
                            aggregate_candle_data(payloads)["processed"], 1
                        )
                    else:
                        collect_derived(candle, DAY, DAY + 2 * MINUTE)
                    for minute, price in ((0, 350), (2, 120)):
                        at = DAY + minute * MINUTE
                        write(symbol, at, MINUTE, ticks([price], start=at))
                    fresh = kind.objects.create(
                        symbol=symbol,
                        date_from=candle.date_from,
                        json_data=candle.json_data,
                    )
                    if bound is None:
                        self.assertEqual(
                            aggregate_candle_data(payloads)["processed"], 2
                        )
                    else:
                        collect_derived(candle, DAY + 2 * MINUTE, DAY + 3 * MINUTE)
                        collect_derived(fresh, DAY, DAY + 3 * MINUTE)
                    candle.refresh_from_db()
                    self.assertEqual(
                        list(candle.get_candle_data()), list(fresh.get_candle_data())
                    )
                    self.assertEqual(self.state(candle)[0][2], 350)

    def test_clipped_fixed_retry_rebuilds_whole_saved_windows(self):
        for window, step in (("1h", HOUR), ("4min", 4 * MINUTE)):
            with self.subTest(window=window):
                sym, c = self.model(TimeBasedCandle, window=window)
                seconds = step.total_seconds()
                write(
                    sym,
                    DAY,
                    24 * HOUR,
                    ticks(
                        [350, 110, 125, 450],
                        offsets=[1, seconds / 2 + 1, seconds + 1, seconds * 1.5 + 1],
                    ),
                )
                collect_derived(c, DAY, DAY + 2 * step)
                saved = self.state(c)
                self.assertEqual(len(saved), 2)
                collect_derived(c, DAY + step / 2, DAY + step * 1.5, retry=True)
                self.assertEqual(self.state(c), saved)

    def test_clipped_fixed_retry_preserves_unrebuildable_window(self):
        sym, c = self.model(TimeBasedCandle, window="1h")
        write(sym, DAY, HOUR, ticks([350, 110], offsets=[1, 2400]))
        later = write(sym, DAY + HOUR, HOUR, ticks([450], start=DAY + HOUR))
        collect_derived(c, DAY, DAY + 2 * HOUR)
        saved = self.state(c)
        later.delete()
        with self.assertRaisesRegex(ValueError, "complete saved window"):
            collect_derived(c, DAY + HOUR / 2, DAY + HOUR * 1.5, retry=True)
        self.assertEqual(self.state(c), saved)

    def test_completed_adaptive_candles_keep_only_resume_state(self):
        sym, c = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        write(sym, DAY - 24 * HOUR, 24 * HOUR, ticks([10], start=DAY - 24 * HOUR))
        for minute in range(10):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([100 + minute], start=at))
        collect_derived(c, DAY, DAY + 10 * MINUTE)
        self.assertEqual(len(self.state(c)), 10)
        for cache in CandleCache.objects.filter(candle=c):
            self.assertNotIn("next", cache.json_data)
            self.assertEqual(cache.json_data["history_from"], DAY)
            self.assertEqual(
                set(cache.json_data),
                {"date", "sample_value", "target_value", "history_from"},
            )

    def test_cross_day_target_change(self):
        sym, c = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        day = 24 * HOUR
        write(sym, DAY - day, day, ticks([50, 60], start=DAY - day))
        write(sym, DAY, day, ticks([100], start=DAY))
        write(sym, DAY + day, MINUTE, ticks([110], start=DAY + day))
        collect_derived(c, DAY, DAY + day)
        self.assertEqual(self.state(c), [])
        write(sym, DAY - day, day, ticks([50], start=DAY - day))
        collect_derived(c, DAY + day, DAY + day + MINUTE)
        self.assertEqual(len(self.state(c)), 2)

    def test_cold_adaptive_retry(self):
        sym, c = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        day = 24 * HOUR
        for i in (0, 1):
            start = DAY + i * day
            write(sym, start, day, ticks([10, 20], start=start))
        collect_derived(c, DAY, DAY + day * 2, retry=True)
        actual = self.state(c)
        self.assertEqual(len(actual), 1)
        collect_derived(c, DAY, DAY + day * 2)
        self.assertEqual(actual, self.state(c))

    def test_fixed_retry_gap(self):
        sym, c = self.model(TimeBasedCandle, window="3min")
        write(sym, DAY, MINUTE, ticks([100], start=DAY))
        collect_derived(c, DAY, DAY + MINUTE)
        for i, p in ((1, 350), (2, 110)):
            write(sym, DAY + i * MINUTE, MINUTE, ticks([p], start=DAY + i * MINUTE))
        collect_derived(c, DAY + 2 * MINUTE, DAY + 3 * MINUTE, retry=True)
        actual = self.state(c)
        self.assertEqual((actual[0][1], actual[0][3]), (3, 350))
        collect_derived(c, DAY, DAY + 3 * MINUTE, retry=True)
        self.assertEqual(actual, self.state(c))

    def test_short_retry_does_not_iterate_from_an_older_completed_window(self):
        sym, candle = self.model(TimeBasedCandle, window="1min")
        for at in (DAY, DAY + 24 * HOUR):
            write(sym, at, MINUTE, ticks([100], start=at))
        collect_derived(candle, DAY, DAY + MINUTE)
        visited = []

        def windows(start, end, step):
            for window in iter_chunks(start, end, step):
                visited.append(window)
                yield window

        with patch(
            "quant_tick.models.candle_types.time_based_candles.iter_chunks", windows
        ):
            collect_derived(
                candle, DAY + 24 * HOUR, DAY + 24 * HOUR + MINUTE, retry=True
            )
        self.assertEqual(len(visited), 1)
        self.assertEqual(len(self.state(candle)), 2)

    def test_recent_retry_resumes_invalidated_fixed_candles(self):
        for partial in (None, False, True):
            with self.subTest(partial_retry=partial):
                symbol, candle = self.model(TimeBasedCandle, window="1min")
                for index in range(6):
                    at = DAY + index * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + index], start=at))
                end = DAY + 6 * MINUTE
                collect_derived(candle, DAY, end)
                write(symbol, DAY + MINUTE, MINUTE, ticks([999], start=DAY + MINUTE))
                if partial is not None:
                    collect_derived(
                        candle, DAY + MINUTE, DAY + 2 * MINUTE, retry=partial
                    )
                collect_derived(candle, DAY + 4 * MINUTE, end, retry=True)
                collect_derived(candle, DAY, end)
                self.assertEqual(
                    [row[-1] for row in self.state(candle)],
                    [100, 999, 102, 103, 104, 105],
                )

    def test_fixed_repair_uses_the_saved_start_after_a_gap(self):
        for prefix in ("saved", "unrelated", "none"):
            for operation in ("retry", "callback"):
                with self.subTest(prefix=prefix, operation=operation):
                    symbol = self.get_symbol(api_symbol=f"restart-{prefix}-{operation}")
                    candle = TimeBasedCandle.objects.create(
                        symbol=symbol,
                        json_data={"source_data": FileData.RAW, "window": "1min"},
                    )
                    start = DAY + 3 * HOUR
                    end = start + 3 * MINUTE
                    if prefix == "saved":
                        write(symbol, DAY, MINUTE, ticks([100]))
                        collect_derived(candle, DAY, DAY + MINUTE)
                    for index in range(3):
                        at = start + index * MINUTE
                        write(symbol, at, MINUTE, ticks([200 + index], start=at))
                    collect_derived(
                        candle,
                        start if prefix == "saved" else DAY,
                        end,
                        retry=prefix == "saved",
                    )
                    if prefix == "unrelated":
                        old = DAY - 72 * HOUR
                        write(symbol, old, MINUTE, ticks([55], start=old))
                    write(symbol, start, MINUTE, ticks([999], start=start))
                    restart = CandleCache.objects.get(candle=candle, frequency=0)
                    self.assertEqual(restart.timestamp, start)
                    if operation == "callback":
                        self.callback(symbol, end)
                    else:
                        collect_derived(candle, start, end, retry=True)
                    self.assertEqual(
                        [row[-1] for row in self.state(candle)],
                        ([100] if prefix == "saved" else []) + [999, 201, 202],
                    )

    def test_fixed_retry_resumes_available_minutes_across_a_permitted_gap(self):
        for partial_repair in (False, True):
            with self.subTest(partial_repair=partial_repair), transaction.atomic():
                symbol, candle = self.model(TimeBasedCandle, window="1min")
                start, end = DAY + 55 * MINUTE, DAY + 62 * MINUTE
                for i in (0, 1, 2, 4, 5, 6):
                    at = start + i * MINUTE
                    write(symbol, at, MINUTE, ticks([100 + i], start=at))
                if partial_repair:
                    candle.candles(start, end, max_gap=MAX_CALLBACK_CANDLE_GAP)
                    at = start + MINUTE
                    write(symbol, at, MINUTE, ticks([999], start=at))
                collect_derived(candle, start, start + 2 * MINUTE)
                with patch(
                    "quant_tick.services.aggregate_candles.get_current_time",
                    return_value=end,
                ):
                    result = aggregate_candle_data(
                        [
                            {
                                "exchange": symbol.exchange,
                                "api_symbol": symbol.api_symbol,
                                "timestamp_from": DAY + HOUR,
                            }
                        ]
                    )
                self.assertEqual(result, {"ok": True, "processed": 1})
                self.callback(symbol, end)
                fresh = TimeBasedCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                fresh.candles(start, end, max_gap=MAX_CALLBACK_CANDLE_GAP)
                self.assertEqual(self.state(candle), self.state(fresh))
                transaction.set_rollback(True)

    def test_fixed_correction_preserves_independent_later_candles_and_append(self):
        symbol, candle = self.model(TimeBasedCandle, window="1min")
        later = DAY + 3 * HOUR
        for at, price in (
            (DAY, 100),
            (DAY + MINUTE, 101),
            (later, 200),
            (later + MINUTE, 201),
        ):
            write(symbol, at, MINUTE, ticks([price], start=at))
        collect_derived(candle, DAY, DAY + 2 * MINUTE)
        collect_derived(candle, later, later + 2 * MINUTE, retry=True)
        saved = list(
            CandleData.objects.filter(candle=candle, timestamp__gte=later).values()
        )
        for price in (998, 999):
            at = DAY + MINUTE
            write(symbol, at, MINUTE, ticks([price], start=at))
            self.assertEqual(
                list(
                    CandleData.objects.filter(
                        candle=candle, timestamp__gte=later
                    ).values()
                ),
                saved,
            )
            self.assertEqual(
                CandleCache.objects.filter(candle=candle, frequency=0).count(), 1
            )
        self.callback(symbol, later + 2 * MINUTE)
        self.assertEqual([row[-1] for row in self.state(candle)], [100, 999, 200, 201])
        at = later + 2 * MINUTE
        write(symbol, at, MINUTE, ticks([202], start=at))
        self.callback(symbol, at + MINUTE)
        self.assertEqual(
            [row[-1] for row in self.state(candle)], [100, 999, 200, 201, 202]
        )
        self.assertEqual(
            list(
                CandleData.objects.filter(pk__in=[row["id"] for row in saved]).values()
            ),
            saved,
        )

    def test_partial_fixed_rebuild_resumes_before_retained_later_checkpoints(self):
        for partial_retry in (None, False, True):
            for retain_later in (False, True):
                with (
                    self.subTest(
                        partial_retry=partial_retry, retain_later=retain_later
                    ),
                    transaction.atomic(),
                ):
                    symbol, candle = self.model(TimeBasedCandle, window="30min")
                    write(symbol, DAY, HOUR, ticks([100, 110], offsets=[1, 1801]))
                    if retain_later:
                        write(
                            symbol,
                            DAY + HOUR,
                            HOUR,
                            ticks([120, 130], start=DAY + HOUR, offsets=[1, 1801]),
                        )
                    end = DAY + (2 if retain_later else 1) * HOUR
                    collect_derived(candle, DAY, end)
                    write(symbol, DAY, HOUR, ticks([101, 111], offsets=[1, 1801]))
                    if partial_retry is not None:
                        collect_derived(
                            candle, DAY, DAY + 30 * MINUTE, retry=partial_retry
                        )
                    self.callback(symbol, end)
                    self.callback(symbol, end)
                    fresh = TimeBasedCandle.objects.create(
                        symbol=symbol, json_data=candle.json_data
                    )
                    collect_derived(fresh, DAY, end)
                    self.assertEqual(
                        list(candle.get_candle_data()), list(fresh.get_candle_data())
                    )
                    transaction.set_rollback(True)

    def test_last_hour_retry_of_compacted_cache_preserves_the_other_hours(self):
        for prior_day in (False, True):
            with self.subTest(prior_day=prior_day), transaction.atomic():
                symbol, candle = self.model(TimeBasedCandle, window="1h")
                end = DAY + 24 * HOUR
                for hour in range(24):
                    at = DAY + hour * HOUR
                    write(symbol, at, HOUR, ticks([100 + hour], start=at))
                if prior_day:
                    at = DAY - 24 * HOUR
                    write(symbol, at, 24 * HOUR, ticks([50], start=at))
                collect_derived(candle, DAY - 24 * HOUR if prior_day else DAY, end)
                storage.convert_candle_cache_to_daily(candle)
                self.assertEqual(
                    CandleCache.objects.filter(candle=candle, frequency=1440).count(),
                    1 + int(prior_day),
                )
                saved = list(
                    CandleData.objects.filter(
                        candle=candle, timestamp__lt=end - HOUR
                    ).values()
                )
                expected = self.state(candle)
                original = TradeData.get_data_frame
                reads = []

                def read(row, *args, reads=reads, original=original, **kwargs):
                    reads.append(row.timestamp)
                    return original(row, *args, **kwargs)

                with patch.object(TradeData, "get_data_frame", read):
                    collect_derived(candle, end - HOUR, end, retry=True)
                self.assertEqual(reads, [end - HOUR])
                self.assertEqual(self.state(candle), expected)
                self.assertEqual(
                    list(
                        CandleData.objects.filter(
                            candle=candle, timestamp__lt=end - HOUR
                        ).values()
                    ),
                    saved,
                )

                transaction.set_rollback(True)

    def test_january_callback_retry_emits_the_pending_december_candle(self):
        january = pd.Timestamp("2026-01-01T00:00Z")
        december = january - 24 * HOUR
        empty = ticks([1]).iloc[:0]
        for cls, tail, partial_repair, exact, tied in (
            (ConstantCandle, False, False, False, False),
            (AdaptiveCandle, False, False, False, False),
            (ConstantCandle, True, False, False, False),
            (AdaptiveCandle, True, False, False, False),
            (ConstantCandle, True, True, False, False),
            (AdaptiveCandle, True, True, False, False),
            (ConstantCandle, True, True, True, False),
            (AdaptiveCandle, True, True, True, False),
            (ConstantCandle, True, True, False, True),
            (AdaptiveCandle, True, True, False, True),
        ):
            with self.subTest(
                kind=cls.__name__,
                tail=tail,
                partial=partial_repair,
                exact=exact,
                tied=tied,
            ):
                config = (
                    {"target_value": 3}
                    if cls is ConstantCandle
                    else {
                        "moving_average_number_of_days": 7,
                        "target_candles_per_day": 1,
                    }
                )
                symbol = self.get_symbol(
                    api_symbol=f"new-year-{cls.__name__}-{tail}-{partial_repair}-{exact}-{tied}"
                )
                candle = cls.objects.create(
                    symbol=symbol,
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": "notional",
                        "cache_reset": "year",
                        **config,
                    },
                )
                if cls is AdaptiveCandle:
                    for offset in range(7, 0, -1):
                        at = december - offset * 24 * HOUR
                        write(symbol, at, 24 * HOUR, ticks([50, 51, 52], start=at))
                    for hour in range(23):
                        write(symbol, december + hour * HOUR, HOUR, empty)
                    for minute in range(58):
                        write(
                            symbol,
                            december + 23 * HOUR + minute * MINUTE,
                            MINUTE,
                            empty,
                        )
                start = january - 2 * MINUTE
                prices = [10, 20, 30] if exact else [10, 20, 30, 40, 50]
                offsets = [0] * len(prices) if tied else range(len(prices))
                write(
                    symbol, start, MINUTE, ticks(prices, start=start, offsets=offsets)
                )
                if tail:
                    at = january - MINUTE
                    write(
                        symbol,
                        at,
                        MINUTE,
                        ticks([60, 61, 62] if exact else [60], start=at),
                    )
                if partial_repair:
                    write(symbol, january, MINUTE, ticks([70, 80, 90], start=january))
                    candle.candles(start, january + MINUTE, max_gap=MINUTE)
                    write(
                        symbol,
                        start,
                        MINUTE,
                        ticks(
                            [price + 1 for price in prices],
                            start=start,
                            offsets=offsets,
                        ),
                    )
                collect_derived(candle, start, january - MINUTE)
                saved = list(CandleData.objects.filter(candle=candle).values())
                write(symbol, january, MINUTE, ticks([60, 70, 80, 90], start=january))
                end = january + MINUTE
                with patch(
                    "quant_tick.services.aggregate_candles.get_current_time",
                    return_value=end,
                ):
                    result = aggregate_candle_data(
                        [
                            {
                                "exchange": symbol.exchange,
                                "api_symbol": symbol.api_symbol,
                                "timestamp_from": january,
                            }
                        ]
                    )
                self.assertEqual(result, {"ok": True, "processed": 1})
                if not tied:
                    self.assertEqual(
                        list(
                            CandleData.objects.filter(
                                pk__in=[row["id"] for row in saved]
                            ).values()
                        ),
                        saved,
                    )
                fresh = cls.objects.create(symbol=symbol, json_data=candle.json_data)
                fresh.candles(start, end, max_gap=MAX_CALLBACK_CANDLE_GAP)
                self.assertEqual(
                    list(candle.get_candle_data()), list(fresh.get_candle_data())
                )

    def test_independent_fixed_retry_ignores_unprocessed_trades_before_its_window(self):
        for intervening in (False, True):
            with self.subTest(intervening=intervening):
                symbol, candle = self.model(TimeBasedCandle, window="1min")
                write(symbol, DAY, MINUTE, ticks([100]))
                collect_derived(candle, DAY, DAY + MINUTE)
                start = DAY + 3 * HOUR
                if intervening:
                    at = start - MINUTE
                    write(symbol, at, MINUTE, ticks([150], start=at))
                write(symbol, start, MINUTE, ticks([200], start=start))
                collect_derived(candle, start, start + MINUTE, retry=True)
                self.assertEqual([row[-1] for row in self.state(candle)], [100, 200])

    def test_repeated_warmup_corrections_retain_initial_checkpoint(self):
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        day = 24 * HOUR
        write(symbol, DAY, day, ticks([100]))
        for index in (1, 2):
            at = DAY + index * day
            write(symbol, at, day, ticks([100, 110], start=at))
        collect_derived(candle, DAY + day, DAY + 3 * day)
        for price in (110, 120):
            write(symbol, DAY, day, ticks([price]))
            self.assertEqual(CandleCache.objects.filter(candle=candle).count(), 1)
            cache = CandleCache.objects.get(candle=candle)
            self.assertEqual((cache.timestamp, cache.frequency), (DAY + day, 0))
        collect_derived(candle, DAY + 2 * day, DAY + 3 * day)
        fresh = AdaptiveCandle.objects.create(symbol=symbol, json_data=candle.json_data)
        collect_derived(fresh, DAY + day, DAY + 3 * day)
        self.assertEqual(self.state(candle), self.state(fresh))

    def test_january_repair_preserves_december_candle_across_tolerated_gap(self):
        january = pd.Timestamp("2026-01-01T00:00Z")
        december = january - 24 * HOUR
        empty = ticks([1]).iloc[:0]
        for cls in (ConstantCandle, AdaptiveCandle):
            with self.subTest(kind=cls.__name__):
                config = (
                    {"target_value": 2}
                    if cls is ConstantCandle
                    else {
                        "moving_average_number_of_days": 7,
                        "target_candles_per_day": 1,
                    }
                )
                symbol, candle = self.model(
                    cls, sample_type="notional", cache_reset="year", **config
                )
                for offset in range(7, 0, -1):
                    at = december - offset * 24 * HOUR
                    write(symbol, at, 24 * HOUR, ticks([80, 90], start=at))
                for hour in range(23):
                    write(symbol, december + hour * HOUR, HOUR, empty)
                for minute in range(59):
                    at = december + 23 * HOUR + minute * MINUTE
                    frame = ticks([100], start=at) if minute == 58 else empty
                    write(symbol, at, MINUTE, frame)
                write(symbol, january, MINUTE, ticks([110], start=january))
                candle.candles(january - 2 * MINUTE, january + MINUTE, max_gap=MINUTE)
                saved = list(CandleData.objects.filter(candle=candle).values())
                self.assertEqual(len(saved), 1)
                self.assertTrue(saved[0]["incomplete"])
                write(symbol, january, MINUTE, ticks([999], start=january))
                collect_derived(candle, january, january + MINUTE)
                self.assertEqual(
                    list(CandleData.objects.filter(candle=candle).values()), saved
                )
                candle.candles(january, january + MINUTE, max_gap=MINUTE)
                cache = CandleCache.objects.filter(candle=candle).latest("timestamp")
                self.assertEqual(cache.json_data["next"]["high"], 999)

    def test_threshold_repair_rebuilds_completed_and_pending_shared_opening(self):
        for finish_pending in (False, True):
            with self.subTest(finish_pending=finish_pending):
                symbol, candle = self.model(
                    ConstantCandle, sample_type="notional", target_value=2
                )
                write(symbol, DAY, MINUTE, ticks([100, 110, 120], offsets=[0, 0, 0]))
                write(symbol, DAY + MINUTE, MINUTE, ticks([130], start=DAY + MINUTE))
                end = DAY + (2 if finish_pending else 1) * MINUTE
                collect_derived(candle, DAY, end)
                saved = self.state(candle)
                if finish_pending:
                    collect_derived(candle, DAY + MINUTE, end, retry=True)
                    self.assertEqual(self.state(candle), saved)
                write(symbol, DAY + MINUTE, MINUTE, ticks([999], start=DAY + MINUTE))
                collect_derived(candle, DAY, DAY + 2 * MINUTE)
                fresh = ConstantCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, DAY, DAY + 2 * MINUTE)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertEqual(len(self.state(candle)), 2)

    def test_threshold_tail_correction_preserves_unaffected_completed_candles(self):
        query_counts = []
        for count in (8, 32):
            with self.subTest(count=count):
                symbol, candle = self.model(
                    ConstantCandle, sample_type="notional", target_value=2
                )
                for index in range(count):
                    at = DAY + index * MINUTE
                    prices = [100] if index == 0 else [100 + index, 200 + index]
                    write(symbol, at, MINUTE, ticks(prices, start=at))
                end = DAY + count * MINUTE
                collect_derived(candle, DAY, end)
                saved = list(CandleData.objects.filter(candle=candle).values())
                self.assertEqual(len(saved), count - 1)
                at = end - MINUTE
                with CaptureQueriesContext(connection) as queries:
                    write(symbol, at, MINUTE, ticks([999, 998], start=at))
                query_counts.append(len(queries))
                self.assertEqual(
                    list(CandleData.objects.filter(candle=candle).values()), saved[:-1]
                )
                collect_derived(candle, at, end)
                fresh = ConstantCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, DAY, end)
                self.assertEqual(self.state(candle), self.state(fresh))
        self.assertEqual(query_counts[0], query_counts[1])
        self.assertLessEqual(query_counts[1], 32)

    def test_january_callback_retry_preserves_completed_december_shared_opening(self):
        january = pd.Timestamp("2026-01-01T00:00Z")
        for gap, tied in ((True, True), (True, False), (False, True)):
            with self.subTest(gap=gap, tied=tied):
                symbol, candle = self.model(
                    ConstantCandle,
                    sample_type="notional",
                    target_value=3,
                    cache_reset="year",
                )
                december = january - (2 if gap else 1) * MINUTE
                write(
                    symbol,
                    december,
                    MINUTE,
                    ticks(
                        [10, 20, 30, 40, 50],
                        start=december,
                        offsets=[0] * 5 if tied else range(5),
                    ),
                )
                write(symbol, january, MINUTE, ticks([60, 70, 80], start=january))
                end = january + MINUTE
                candle.candles(december, end, max_gap=MINUTE)
                saved = self.state(candle)
                december_rows = list(
                    CandleData.objects.filter(candle=candle, timestamp__lt=january)
                    .order_by("pk")
                    .values()
                )
                with patch(
                    "quant_tick.services.aggregate_candles.get_current_time",
                    return_value=end,
                ):
                    result = aggregate_candle_data(
                        [
                            {
                                "exchange": symbol.exchange,
                                "api_symbol": symbol.api_symbol,
                                "timestamp_from": january,
                            }
                        ]
                    )
                self.assertEqual(result, {"ok": True, "processed": 1})
                self.assertEqual(self.state(candle), saved)
                self.assertEqual(
                    list(
                        CandleData.objects.filter(candle=candle, timestamp__lt=january)
                        .order_by("pk")
                        .values()
                    ),
                    december_rows,
                )

    def test_tail_correction_loads_only_boundary_checkpoints(self):
        symbol, candle = self.model(TimeBasedCandle, window="1min")
        for index in range(256):
            at = DAY + index * MINUTE
            write(symbol, at, MINUTE, ticks([100], start=at))
        collect_derived(candle, DAY, DAY + 256 * MINUTE)
        self.assertEqual(CandleCache.objects.filter(candle=candle).count(), 256)
        from_db = CandleCache.from_db
        loaded = []

        def read(cls, *args, **kwargs):
            row = from_db(*args, **kwargs)
            loaded.append(row.pk)
            return row

        with patch.object(CandleCache, "from_db", classmethod(read)):
            at = DAY + 255 * MINUTE
            write(symbol, at, MINUTE, ticks([999], start=at))
        self.assertLess(len(loaded), 10)
        self.assertEqual(
            CandleCache.objects.filter(candle=candle, frequency__gt=0).count(), 255
        )
        restart = CandleCache.objects.get(candle=candle, frequency=0)
        self.assertEqual(restart.timestamp, DAY + 255 * MINUTE)

    def test_cache_boundary_includes_covering_daily_and_restart_intervals(self):
        _, candle = self.model(TimeBasedCandle, window="1h")
        caches = CandleCache.objects.bulk_create(
            [
                CandleCache(candle=candle, timestamp=DAY, frequency=1440),
                CandleCache(candle=candle, timestamp=DAY + 24 * HOUR, frequency=1440),
                CandleCache(candle=candle, timestamp=DAY + 48 * HOUR, frequency=0),
            ]
        )
        for at, affected in (
            (DAY - MINUTE, caches),
            (DAY + HOUR, caches),
            (DAY + 24 * HOUR, caches[1:]),
            (DAY + 48 * HOUR, caches[2:]),
            (DAY + 48 * HOUR + MINUTE, []),
        ):
            with self.subTest(at=at):
                self.assertCountEqual(
                    candle.get_cache_ids_from_boundary(at), [row.pk for row in affected]
                )

    def test_fixed_daily_summary_resume_reads(self):
        sym, c = self.model(
            TimeBasedCandle, window="1d", min_volume_exponent=1, min_notional_exponent=1
        )
        for i in range(24):
            write(sym, DAY + i * HOUR, HOUR, ticks([100 + i], start=DAY + i * HOUR))
        orig = TradeData.get_data_frame
        calls = []

        def record(self, *args, **kw):
            calls.append(self.pk)
            return orig(self, *args, **kw)

        with patch.object(TradeData, "get_data_frame", new=record):
            for i in range(24):
                collect_derived(c, DAY + i * HOUR, DAY + (i + 1) * HOUR)
        self.assertEqual(self.state(c)[0][1], 24)
        self.assertLessEqual(len(calls), 24)

    def test_unchanged_inputs_can_resume_after_trade_compaction(self):
        sym, c = self.model(TimeBasedCandle, window="2h")
        for i in range(60):
            at = DAY + i * MINUTE
            frame = ticks([100 + i], start=at)
            frame["timestamp"] = frame.timestamp.astype(
                "datetime64[ms, UTC]" if i < 30 else "datetime64[us, UTC]"
            )
            write(sym, at, MINUTE, frame)
        collect_derived(c, DAY, DAY + HOUR)
        storage.convert_trade_data(
            sym, TradeData.objects.filter(symbol=sym), DAY, DAY + HOUR
        )
        self.assertEqual(TradeData.objects.filter(symbol=sym).count(), 1)
        write(sym, DAY + HOUR, HOUR, ticks([200], start=DAY + HOUR))
        c.refresh_from_db()
        original = TradeData.get_data_frame
        reads = []

        def read(row, *args, **kwargs):
            reads.append(row.pk)
            return original(row, *args, **kwargs)

        compacted = TradeData.objects.get(symbol=sym, timestamp=DAY)
        with patch.object(TradeData, "get_data_frame", read):
            collect_derived(c, DAY + HOUR, DAY + 2 * HOUR)
        self.assertEqual(reads.count(compacted.pk), 0)
        actual = self.state(c)
        self.assertEqual((actual[0][1], actual[0][-1]), (61, 200))
        collect_derived(c, DAY, DAY + 2 * HOUR, retry=True)
        self.assertEqual(actual, self.state(c))

    def test_yearly_reset_appends_without_replaying_december(self):
        january = pd.Timestamp("2027-01-01T00:00Z")
        day = 24 * HOUR
        december = january - day
        end = january + day
        for kind, extra in (
            (ConstantCandle, {"target_value": 2}),
            (
                AdaptiveCandle,
                {"moving_average_number_of_days": 7, "target_candles_per_day": 1},
            ),
        ):
            with (
                self.subTest(kind=kind.__name__),
                patch("quant_tick.models.candles.get_current_time", return_value=end),
            ):
                symbol, candle = self.model(
                    kind, sample_type="notional", cache_reset="year", **extra
                )
                for offset in range(7, 0, -1):
                    at = december - offset * day
                    write(symbol, at, day, ticks([90, 95], start=at))
                write(symbol, december, day, ticks([100, 110, 120], start=december))
                candle.candles(december, january)
                saved = list(CandleData.objects.filter(candle=candle).values())
                self.assertTrue(saved)
                write(symbol, january, day, ticks([130, 140, 150], start=january))
                original = TradeData.get_data_frame
                reads = []

                def read(row, *args, _reads=reads, _original=original, **kwargs):
                    _reads.append(row.timestamp)
                    return _original(row, *args, **kwargs)

                with patch.object(TradeData, "get_data_frame", read):
                    candle.candles(january, end)
                self.assertEqual(reads, [january])
                self.assertEqual(
                    list(
                        CandleData.objects.filter(
                            candle=candle, timestamp__lt=january
                        ).values()
                    ),
                    saved,
                )
                self.assertEqual(
                    CandleData.objects.filter(candle=candle, timestamp__gte=january)
                    .earliest("timestamp")
                    .timestamp,
                    january,
                )
                if kind is AdaptiveCandle:
                    self.assertEqual(
                        CandleCache.objects.filter(candle=candle)
                        .latest("timestamp")
                        .json_data["target_value"],
                        Decimal(15) / 7,
                    )
