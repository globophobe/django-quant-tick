from unittest.mock import patch

import pandas as pd
import time_machine

from quant_tick.constants import Exchange
from quant_tick.exchanges.api import exchange_candles

from .base import HOUR, MINUTE, START, CollectionRetryTestCase, ms


class CandleFetchMarkerTest(CollectionRetryTestCase):
    def test_future_requests_leave_unclosed_hours_available_for_collection(self):
        venue = Exchange.COINBASE
        symbol = self.symbols[venue]
        end = START + 3 * HOUR
        for retry in (False, True):
            with self.subTest(retry=retry):
                self.candles(venue).delete()
                self.market.set_candles(START, 1, HOUR)
                with time_machine.travel(START + HOUR, tick=False):
                    exchange_candles(symbol, START, end, resolution="1h", retry=retry)
                    marker = self.candles(venue).get().json_data["_fetched_until"]
                    self.assertEqual(marker, START + HOUR)

                self.market.set_candles(START, 3, HOUR)
                with time_machine.travel(end, tick=False):
                    exchange_candles(symbol, START, end, resolution="1h")
                self.assertEqual(self.candles(venue).count(), 3)

    def test_incomplete_native_open_does_not_cover_a_missing_closed_candle(self):
        start = START + 9 * HOUR
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            for offset in (HOUR, MINUTE):
                with self.subTest(venue=venue, offset=offset):
                    self.candles(venue).delete()
                    self.market.set_candles(start, 2, HOUR)
                    missing = start + 2 * HOUR - 2 * MINUTE
                    later = missing + HOUR
                    for timestamp in (missing, later):
                        self.market.candles[ms(timestamp)] = ("100", "105", "95", "102")
                    self.collect_candle_window(venue, start, start + 2 * HOUR, True)
                    self.collect_candle_window(
                        venue, missing + offset, later + HOUR, True
                    )
                    self.assertFalse(
                        self.candles(venue).filter(timestamp=missing).exists()
                    )
                    self.market.calls.clear()
                    self.collect_candle_window(venue, start, later + MINUTE)
                    self.assertTrue(self.market.calls)
                    self.assertTrue(
                        self.candles(venue).filter(timestamp=missing).exists()
                    )

    def test_successful_reads_preserve_inspected_tails_when_extending_the_prefix(self):
        start = START + 9 * HOUR
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            for retry in (False, True):
                with self.subTest(venue=venue, retry=retry):
                    self.candles(venue).delete()
                    self.market.set_candles(start - 2 * HOUR, 4, HOUR)
                    end = start + 2 * HOUR + 45 * MINUTE
                    self.collect_candle_window(venue, start, end, retry)
                    for _ in range(2):
                        self.market.calls.clear()
                        self.collect_candle_window(venue, start, end)
                        self.assertEqual(self.market.calls, [])
                    self.assertEqual(self.candles(venue).count(), 2)
                    self.collect_candle_window(venue, start - HOUR, end)
                    self.assertTrue(
                        self.candles(venue).filter(timestamp=start - HOUR).exists()
                    )
                    for _ in range(2):
                        self.market.calls.clear()
                        self.collect_candle_window(venue, start - HOUR, end)
                        self.assertEqual(self.market.calls, [])
                    self.assertNotIn(
                        "_fetched_until", self.candles(venue).last().to_row()
                    )

                    self.candles(venue).delete()
                    self.market.set_candles(start, 3, HOUR)
                    lower, upper = start + HOUR - MINUTE, start + 3 * HOUR
                    self.collect_candle_window(venue, lower, upper, retry)
                    self.assertEqual(self.candles(venue).count(), 2)
                    for _ in range(2):
                        self.market.calls.clear()
                        self.collect_candle_window(venue, lower, upper)
                        self.assertEqual(self.market.calls, [])

    def test_clipped_repeated_reads(self):
        start = START + 9 * HOUR
        for v in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(v=v):
                self.market.set_candles(start, 2, HOUR)
                self.market.candles[ms(start + 2 * HOUR + MINUTE)] = (
                    "100",
                    "105",
                    "95",
                    "102",
                )
                self.collect_candle_window(v, start, start + 4 * HOUR, True)
                self.assertEqual(self.candles(v).count(), 3)
                calls = []
                for _ in range(2):
                    self.market.calls.clear()
                    self.collect_candle_window(v, start, start + 3 * HOUR - MINUTE)
                    calls.append(len(self.market.calls))
                self.assertEqual(calls, [0, 0])

    def test_short_fetch_markers_survive_extending_the_end(self):
        start = START + 9 * HOUR + 58 * MINUTE
        short, long = START + 10 * HOUR + 59 * MINUTE, START + 12 * HOUR + 59 * MINUTE
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(venue=venue):
                self.market.candles = {
                    ms(at): ("100", "105", "95", "102")
                    for at in (start, short, short + HOUR)
                }
                self.collect_candle_window(venue, start, short)
                for end in (short, long, short, long, short):
                    self.market.calls.clear()
                    self.collect_candle_window(venue, start, end)
                    if end == short:
                        self.assertEqual(self.market.calls, [])

    def test_empty_tail_extension_retains_its_native_inspection_marker(self):
        start = START + 9 * HOUR + 59 * MINUTE
        first = start + pd.Timedelta(seconds=59)
        second = START + 11 * HOUR + pd.Timedelta(seconds=1)
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(venue=venue):
                self.market.candles = {
                    ms(at): ("100", "105", "95", "102") for at in (first, second)
                }
                self.collect_candle_window(venue, start, START + 11 * HOUR)
                self.collect_candle_window(venue, start, START + 12 * HOUR)
                for _ in range(2):
                    self.market.calls.clear()
                    self.collect_candle_window(venue, start, START + 12 * HOUR)
                    self.assertEqual(self.market.calls, [])
                self.assertEqual(
                    list(self.candles(venue).values_list("timestamp", flat=True)),
                    [first],
                )
                self.collect_candle_window(venue, start, START + 12 * HOUR + MINUTE)
                self.assertTrue(self.candles(venue).filter(timestamp=second).exists())

    def test_retention_overlap_cannot_bridge_uninspected_native_openings(self):
        venue = Exchange.HYPERLIQUID
        start = START + 9 * HOUR + 4 * MINUTE
        early, missing, late = (
            start + HOUR,
            START + 10 * HOUR + 58 * MINUTE,
            START + 11 * HOUR + 58 * MINUTE,
        )
        cutoff = START + 11 * HOUR
        self.market.candles = {
            ms(at): ("100", "105", "95", "102") for at in (start, early, missing, late)
        }
        choose = self.market.choose

        def observed(lo, hi, key):
            if lo == ms(cutoff):
                self.market.calls.append((key, lo, hi))
                available = (early, late) if hi > ms(START + 12 * HOUR) else (missing,)
                return [(ms(at), *self.market.candles[ms(at)]) for at in available]
            return choose(lo, hi, key)

        with (
            patch(
                "quant_tick.exchanges.hyperliquid.candles.available", return_value=False
            ),
            patch.object(self.market, "choose", side_effect=observed),
        ):
            with patch(
                "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                return_value=START + 100 * HOUR,
            ):
                self.collect_candle_window(venue, start, START + 11 * HOUR + 4 * MINUTE)
            with patch(
                "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                return_value=cutoff + 5000 * HOUR,
            ):
                self.collect_candle_window(venue, start, START + 13 * HOUR, retry=True)
                self.assertFalse(self.candles(venue).filter(timestamp=missing).exists())
                self.market.calls.clear()
                self.collect_candle_window(
                    venue, start, START + 11 * HOUR + 59 * MINUTE
                )
                self.assertTrue(self.market.calls)
                self.assertTrue(self.candles(venue).filter(timestamp=missing).exists())

    def test_shifted_final_open_after_aligned_history(self):
        ten = START + 10 * HOUR
        eleven = ten + HOUR
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            for start, shifted, fetch_end in (
                (ten, ten + 20 * MINUTE, eleven + 30 * MINUTE),
                (ten - HOUR, ten + 59 * MINUTE, eleven + 59 * MINUTE),
            ):
                with self.subTest(venue=venue, shifted=shifted):
                    self.candles(venue).delete()
                    self.market.set_candles(ten - HOUR, 2, HOUR)
                    self.collect_candle_window(venue, start, eleven, retry=True)
                    self.market.candles[ms(shifted)] = ("100", "105", "95", "102")
                    saved = self.candles(venue).filter(timestamp=shifted)
                    self.market.calls.clear()

                    self.collect_candle_window(venue, start, eleven + 29 * MINUTE)
                    self.assertEqual(self.market.calls, [])
                    self.assertFalse(saved.exists())
                    self.collect_candle_window(venue, start, fetch_end)
                    if shifted == ten + 20 * MINUTE:
                        self.assertEqual(len(self.market.calls), 1)
                    else:
                        self.assertTrue(self.market.calls)
                    self.assertTrue(saved.exists())

                    self.collect_candle_window(
                        venue, shifted, shifted + HOUR, retry=True
                    )
                    self.assertTrue(saved.exists())
