from unittest.mock import patch

from django.db import transaction

from quant_tick import storage
from quant_tick.constants import FileData
from quant_tick.lib import iter_chunks
from quant_tick.models import CandleCache, CandleData, TimeBasedCandle, TradeData
from quant_tick.services.aggregate_candles import (
    MAX_CALLBACK_CANDLE_GAP,
    aggregate_candle_data,
)

from .base import (
    DAY,
    HOUR,
    MINUTE,
    CandleCheckpointTestCase,
    collect_derived,
    seed_trades,
    ticks,
    write,
)


class FixedWindowRetryTest(CandleCheckpointTestCase):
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
                self.assertEqual(self.state(candle)[0]["timestamp"], DAY)
                self.assertEqual(self.state(candle)[0]["ticks"], 5 - first_minute)
                for i, price in ((0, 999), (1, 101)):
                    at = DAY + i * MINUTE
                    write(symbol, at, MINUTE, ticks([price], start=at))
                self.callback(symbol, end)
                (bar,) = self.state(candle)
                self.assertEqual(bar["timestamp"], DAY)
                self.assertEqual(bar["ticks"], 5)
                self.assertEqual(
                    (bar["open"], bar["high"], bar["low"], bar["close"]),
                    (999, 999, 101, 104),
                )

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
        repaired = self.state(candle)
        self.assertEqual(
            [row["timestamp"] for row in repaired],
            [DAY - 3 * HOUR, DAY + HOUR, DAY + 9 * HOUR],
        )
        collect_derived(candle, DAY - 3 * HOUR, DAY + 13 * HOUR, retry=True)
        self.assertEqual(self.state(candle), repaired)

    def test_clipped_retry_retains_daily_checkpoint_and_next_day_progress(self):
        sym, c = self.model(TimeBasedCandle, window="1h")
        seed_trades(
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

    def test_clipped_four_hour_retry_keeps_the_empty_windows_opening(self):
        for late_trade in (False, True):
            with self.subTest(late_trade=late_trade):
                sym, c = self.model(TimeBasedCandle, window="4h")
                prices = [900] if late_trade else [500, 900]
                offsets = (
                    [8 * 3600 + 600] if late_trade else [4 * 3600 + 600, 8 * 3600 + 600]
                )
                seed_trades(sym, DAY, 24 * HOUR, ticks(prices, offsets=offsets))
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
                self.assertEqual(
                    result[0]["timestamp"], DAY if late_trade else DAY + 4 * HOUR
                )
                if late_trade:
                    # The trade replacement invalidated the entire old tail.
                    collect_derived(c, DAY + 4 * HOUR, DAY + 24 * HOUR)
                    result = self.state(c)
                collect_derived(c, DAY, DAY + 24 * HOUR, retry=True)
                self.assertEqual(self.state(c), result)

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

    def test_fixed_retry_gap(self):
        sym, c = self.model(TimeBasedCandle, window="3min")
        write(sym, DAY, MINUTE, ticks([100], start=DAY))
        collect_derived(c, DAY, DAY + MINUTE)
        for i, p in ((1, 350), (2, 110)):
            write(sym, DAY + i * MINUTE, MINUTE, ticks([p], start=DAY + i * MINUTE))
        collect_derived(c, DAY + 2 * MINUTE, DAY + 3 * MINUTE, retry=True)
        actual = self.state(c)
        self.assertEqual((actual[0]["ticks"], actual[0]["high"]), (3, 350))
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
                    [row["close"] for row in self.state(candle)],
                    [100, 999, 102, 103, 104, 105],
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

    def test_last_hour_retry_of_compacted_cache_preserves_the_other_hours(self):
        for prior_day in (False, True):
            with self.subTest(prior_day=prior_day), transaction.atomic():
                symbol, candle = self.model(TimeBasedCandle, window="1h")
                end = DAY + 24 * HOUR
                for hour in range(24):
                    at = DAY + hour * HOUR
                    seed_trades(symbol, at, HOUR, ticks([100 + hour], start=at))
                if prior_day:
                    at = DAY - 24 * HOUR
                    seed_trades(symbol, at, 24 * HOUR, ticks([50], start=at))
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
                self.assertEqual(
                    [row["close"] for row in self.state(candle)], [100, 200]
                )
