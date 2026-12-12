from decimal import Decimal
from unittest.mock import patch

import pandas as pd
from django.db import transaction

from quant_tick import storage
from quant_tick.constants import FileData
from quant_tick.models import (
    AdaptiveCandle,
    CandleCache,
    CandleData,
    TaskState,
    TradeData,
)
from quant_tick.services.aggregate_candles import MAX_CALLBACK_CANDLE_GAP

from .base import (
    DAY,
    HOUR,
    MINUTE,
    CandleCheckpointTestCase,
    collect_derived,
    seed_empty_partitions,
    seed_trades,
    ticks,
    write,
)


class AdaptiveRecoveryTest(CandleCheckpointTestCase):
    def test_adaptive_repair_requires_the_original_start_after_a_skipped_day(self):
        day = 24 * HOUR
        symbol, candle = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        for at in (DAY, DAY + day):
            seed_trades(symbol, at, day, ticks([100], start=at))
        candle.candles(DAY, DAY + 2 * day)
        cache = CandleCache.objects.get(candle=candle)
        self.assertEqual(cache.timestamp, DAY + day)
        del cache.json_data["history_from"]
        cache.save(update_fields=["json_data"])

        warmup = DAY - day
        with self.assertRaisesRegex(ValueError, "missing history_from"):
            candle.candles(DAY + day, DAY + 2 * day, retry=True)
        with self.assertRaisesRegex(ValueError, "missing history_from"):
            write(symbol, warmup, day, ticks([100], start=warmup))
        self.assertFalse(
            TradeData.objects.filter(symbol=symbol, timestamp=warmup).exists()
        )
        self.assertEqual([row["timestamp"] for row in self.state(candle)], [DAY + day])

        cache.json_data["history_from"] = DAY
        cache.save(update_fields=["json_data"])
        write(symbol, warmup, day, ticks([100], start=warmup))
        candle.candles(DAY, DAY + 2 * day)
        self.assertEqual(
            [row["timestamp"] for row in self.state(candle)], [DAY, DAY + day]
        )

    def test_upgraded_adaptive_cache_preserves_skipped_days_through_compaction(self):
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
                    api_symbol=f"warmup-{configured}-{compact}-{retry}"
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
                        seed_trades(symbol, at, HOUR, ticks([100], start=at))
                collect_derived(candle, DAY, DAY + 2 * day)
                self.assertEqual(
                    [row["timestamp"] for row in self.state(candle)], [DAY + day]
                )
                for row in CandleCache.objects.filter(candle=candle):
                    # The pre-deploy conversion adds the requested start to d65fd8c state.
                    row.json_data = {
                        k: v
                        for k, v in row.json_data.items()
                        if k in ("date", "target_value", "sample_value", "next")
                    }
                    row.json_data["history_from"] = DAY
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
                    [row["timestamp"] for row in self.state(candle)], [DAY, DAY + day]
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
                    seed_trades(symbol, at, day, ticks([100] * 24, start=at))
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
                    self.assertEqual(
                        [row["timestamp"] for row in self.state(candle)], [start]
                    )
                for at in (start + day, start + 2 * day):
                    write(symbol, at, day, ticks([100] * 24, start=at))
                collect_derived(candle, start, DAY + 2 * day)
                candle.refresh_from_db()
                self.assertEqual(
                    [row["timestamp"] for row in self.state(candle)],
                    [start + i * day for i in range(5)],
                )

    def test_adaptive_repair_does_not_traverse_an_uncollected_prefix(self):
        day = 24 * HOUR
        for gap in (False, True):
            with self.subTest(gap=gap):
                symbol = self.get_symbol(api_symbol=f"uncollected-prefix-{gap}")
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
                    seed_trades(symbol, at, day, ticks([100] * 24, start=at))
                for number in range(1, 10):
                    at = DAY + number * day
                    if gap and number == 1:
                        for hour in range(24):
                            if hour != 12:
                                lower = at + hour * HOUR
                                seed_trades(
                                    symbol, lower, HOUR, ticks([100], start=lower)
                                )
                    else:
                        seed_trades(symbol, at, day, ticks([100] * 24, start=at))
                candle.candles(
                    DAY + day, DAY + 9 * day, max_gap=MAX_CALLBACK_CANDLE_GAP
                )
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

    def test_earlier_adaptive_retry_extends_the_requested_start(self):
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
            seed_trades(symbol, at, day, ticks([100] * 24, start=at))
        collect_derived(candle, DAY + day, DAY + 2 * day)
        write(symbol, DAY + day, day, ticks([200] * 24, start=DAY + day))
        collect_derived(candle, start, start + day, retry=True)
        self.assertEqual([row["timestamp"] for row in self.state(candle)], [start])
        for at in (start + day, start + 2 * day):
            write(symbol, at, day, ticks([100] * 24, start=at))
        collect_derived(candle, start + day, DAY + 2 * day)
        candle.refresh_from_db()
        self.assertEqual(
            [row["timestamp"] for row in self.state(candle)],
            [start + i * day for i in range(5)],
        )

    def test_recent_adaptive_retry_uses_the_upgraded_history_start(self):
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
            seed_trades(symbol, at, HOUR, ticks([100], start=at))
        for i in (1, 2):
            at = DAY + i * day
            seed_trades(symbol, at, day, ticks([100 + i], start=at))
        candle.candles(DAY + day, DAY + 3 * day, max_gap=MAX_CALLBACK_CANDLE_GAP)
        self.assertEqual(len(self.state(candle)), 1)
        cache = CandleCache.objects.get(candle=candle)
        cache.json_data = {
            "history_from": DAY + day,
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

    def collect_via(self, route, candle, start, end):
        if route == "command":
            collect_derived(candle, start, end)
        else:
            self.callback(candle.symbol, end)
            state = TaskState.objects.get()
            self.assertEqual(state.recent_error_count, 0)
            self.assertIsNone(state.next_fetch_at)

    def test_unverified_sources_allow_adaptive_repairs_and_appends(self):
        day = 24 * HOUR
        cases = (
            ("command", 1, "warmup", 0, False),
            ("callback", 1, "warmup", 0, None),
            ("command", 7, "warmup", 2, False),
            ("callback", 7, "warmup", 2, None),
            ("callback", 7, "output", 0, False),
            ("command", 7, "output", 2, False),
            ("callback", 7, "output", 2, None),
        )
        for route, days, period, count, expected_ok in cases:
            with (
                self.subTest(
                    route=route, days=days, period=period, ticks=count, ok=expected_ok
                ),
                transaction.atomic(),
            ):
                symbol, candle = self.model(
                    AdaptiveCandle,
                    sample_type="notional",
                    moving_average_number_of_days=days,
                    target_candles_per_day=2,
                    cache_reset=1440,
                )
                start = DAY + days * day
                end = start + (2 * day if period == "warmup" else day)
                repair_start = DAY if period == "warmup" else start
                # Only the first hour changes. Keep the rest of its day covered.
                for i in range((end - DAY) // day):
                    lower = DAY + i * day
                    span = HOUR if lower == repair_start else day
                    seed_trades(symbol, lower, span, ticks([100 + i] * 8, start=lower))
                seed_empty_partitions(symbol, repair_start + HOUR, HOUR, 23, ok=True)
                candle.candles(start, end, max_gap=MAX_CALLBACK_CANDLE_GAP)

                reference = pd.DataFrame()
                if expected_ok is False:
                    reference = pd.DataFrame(
                        {"notional": [8], "volume": [800], "trades": [8]},
                        index=pd.DatetimeIndex([repair_start], name="timestamp"),
                    )
                (source,) = TradeData.write(
                    symbol,
                    repair_start,
                    repair_start + HOUR,
                    reference,
                    raw_trades=ticks([100] * 8, start=repair_start).iloc[:count],
                )
                self.assertIs(source.ok, expected_ok)
                candle.refresh_from_db()

                self.collect_via(route, candle, start, end)
                candle.refresh_from_db()
                fresh = AdaptiveCandle.objects.create(
                    symbol=symbol, json_data=candle.json_data
                )
                collect_derived(fresh, start, end)
                self.assertEqual(self.state(candle), self.state(fresh))
                self.assertTrue(CandleCache.objects.filter(candle=candle).exists())

                write(symbol, end, HOUR, ticks([200] * 8, start=end))
                self.collect_via(route, candle, start, end + HOUR)
                self.assertTrue(
                    CandleData.objects.filter(
                        candle=candle, timestamp__gte=end
                    ).exists()
                )
                source.refresh_from_db()
                self.assertIs(source.ok, expected_ok)

                # A later verified trade retry must rebuild the best-effort output.
                repaired = write(
                    symbol, repair_start, HOUR, ticks([100] * 4, start=repair_start)
                )
                self.assertIs(repaired.ok, True)
                candle.refresh_from_db()
                self.collect_via(route, candle, start, end + HOUR)
                collect_derived(fresh, start, end + HOUR, retry=True)
                candle.refresh_from_db()
                self.assertEqual(self.state(candle), self.state(fresh))
                transaction.set_rollback(True)

    def test_completed_adaptive_candles_keep_only_resume_state(self):
        sym, c = self.model(
            AdaptiveCandle,
            sample_type="notional",
            moving_average_number_of_days=1,
            target_candles_per_day=1,
        )
        seed_trades(sym, DAY - 24 * HOUR, 24 * HOUR, ticks([10], start=DAY - 24 * HOUR))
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
        seed_trades(sym, DAY - day, day, ticks([50, 60], start=DAY - day))
        seed_trades(sym, DAY, day, ticks([100], start=DAY))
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
            seed_trades(sym, start, day, ticks([10, 20], start=start))
        collect_derived(c, DAY, DAY + day * 2, retry=True)
        actual = self.state(c)
        self.assertEqual(len(actual), 1)
        checkpoint = CandleCache.objects.get(candle=c)

        # The first day has no warmup. Retrying just that day must leave day two intact.
        collect_derived(c, DAY, DAY + day, retry=True)
        self.assertEqual(self.state(c), actual)
        self.assertEqual(CandleCache.objects.get(candle=c), checkpoint)
        collect_derived(c, DAY, DAY + day * 2)
        self.assertEqual(actual, self.state(c))
