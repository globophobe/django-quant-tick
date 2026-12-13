from unittest.mock import patch

import pandas as pd
from django.db import connection
from django.test.utils import CaptureQueriesContext

from quant_tick.models import CandleCache, CandleData, ConstantCandle

from .base import (
    DAY,
    HOUR,
    MINUTE,
    CandleCheckpointTestCase,
    collect_derived,
    ticks,
    write,
)


class ThresholdRecoveryTest(CandleCheckpointTestCase):
    def test_empty_or_reversed_retry_cannot_rewind_an_hourly_checkpoint(self):
        sym, candle = self.model(ConstantCandle, sample_type="notional", target_value=1)
        write(sym, DAY, HOUR, ticks([10, 20, 30], offsets=[1, 61, 121]))
        collect_derived(candle, DAY, DAY + 3 * MINUTE)
        before = self.state(candle)
        self.assertEqual(len(before), 3)
        cache = CandleCache.objects.get(candle=candle)
        for start in (DAY + MINUTE, DAY + 2 * MINUTE):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "after"):
                collect_derived(candle, start, DAY + MINUTE, retry=True)
            self.assertEqual(self.state(candle), before)
            self.assertEqual(CandleCache.objects.get(candle=candle), cache)

    def test_tick_candle_counts_individual_raw_trades_across_partitions(self):
        sym, candle = self.model(ConstantCandle, sample_type="ticks", target_value=3)
        write(sym, DAY, MINUTE, ticks([10, 20]))
        write(sym, DAY + MINUTE, MINUTE, ticks([30, 40], start=DAY + MINUTE))
        for retry in (False, True):
            collect_derived(candle, DAY, DAY + 2 * MINUTE, retry=retry)
            (row,) = self.state(candle)
            self.assertEqual((row["ticks"], row["open"], row["close"]), (3, 10, 30))

    def test_threshold_retry_preserves_candles_sharing_a_partition(self):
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
        result = self.state(candle)
        self.assertEqual([row["ticks"] for row in result], [3, 3, 3])
        collect_derived(candle, DAY + MINUTE, DAY + 3 * MINUTE, retry=True)
        self.assertEqual(self.state(candle), result)
        collect_derived(candle, DAY, DAY + 3 * MINUTE, retry=True)
        self.assertEqual(self.state(candle), result)

    def test_threshold_candle_includes_trades_backfilled_into_a_tolerated_gap(self):
        sym, candle = self.model(ConstantCandle, sample_type="notional", target_value=4)
        for minute, price in ((0, 100), (2, 300), (3, 400)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at, offsets=[1]))
        candle.candles(DAY, DAY + 3 * MINUTE, max_gap=MINUTE)
        candle.candles(DAY + 3 * MINUTE, DAY + 4 * MINUTE, max_gap=MINUTE)
        for minute, price in ((1, 200), (4, 500)):
            at = DAY + minute * MINUTE
            write(sym, at, MINUTE, ticks([price], start=at, offsets=[1]))
        collect_derived(candle, DAY + 4 * MINUTE, DAY + 5 * MINUTE)
        bar = self.state(candle)[0]
        self.assertEqual(bar["ticks"], 4)
        self.assertEqual((bar["open"], bar["high"], bar["close"]), (100, 400, 400))

    def test_threshold_repair_includes_trades_backfilled_before_the_first_candle(self):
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
        self.assertEqual(len(self.state(candle)), 2)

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

    def test_threshold_repair_includes_trades_added_to_a_completed_partition(self):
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

    def test_threshold_retry_matches_resume_for_submicrosecond_trade_timestamps(self):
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

    def test_pending_threshold_source_prefix(self):
        for preceding_file in (False, True):
            with self.subTest(preceding_file=preceding_file):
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
