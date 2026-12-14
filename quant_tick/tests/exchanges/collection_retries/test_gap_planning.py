import pandas as pd

from quant_tick.constants import Exchange

from .base import HOUR, MINUTE, PRODUCTS, START, CollectionRetryTestCase, ms


class CandleGapPlanningTest(CollectionRetryTestCase):
    def test_coinbase_gap_repairs_preserve_neighbors_and_shifted_opens(self):
        exchange = Exchange.COINBASE
        for seconds in (-1, 30):
            with self.subTest(seconds=seconds):
                self.candles(exchange).delete()
                self.market.set_candles(START, 6)
                missing = self.market.candles.pop(ms(START + 2 * MINUTE))
                self.collect(
                    "exchange_candles", exchange, START, START + 6 * MINUTE, retry=False
                )
                self.assertEqual(self.candles(exchange).count(), 5)
                neighbor = self.candles(exchange).get(timestamp=START + 3 * MINUTE)
                del self.market.candles[ms(neighbor.timestamp)]
                shifted = START + 2 * MINUTE + pd.Timedelta(seconds=seconds)
                self.market.candles[ms(shifted)] = missing
                for _ in range(2):
                    self.collect(
                        "exchange_candles",
                        exchange,
                        START,
                        START + 6 * MINUTE,
                        retry=False,
                    )
                    self.assertEqual(self.candles(exchange).count(), 6)
                    self.assertTrue(
                        self.candles(exchange).filter(timestamp=shifted).exists()
                    )
                    self.assertTrue(
                        self.candles(exchange).filter(pk=neighbor.pk).exists()
                    )

    def test_coinbase_gap_planning_includes_completed_shifted_hour(self):
        exchange = Exchange.COINBASE
        start = START + 9 * HOUR + 30 * MINUTE
        self.market.set_candles(start, 1, HOUR)
        for retry, requests in ((False, 1), (False, 1), (True, 2)):
            self.collect(
                "exchange_candles",
                exchange,
                start,
                start + HOUR,
                retry=retry,
                resolution="1h",
            )
            self.assertEqual(len(self.market.calls), requests)
            self.assertEqual(self.candles(exchange).get().timestamp, start)

        self.market.set_candles(start, 2, HOUR)
        self.market.calls.clear()
        self.collect(
            "exchange_candles",
            exchange,
            start + 45 * MINUTE,
            start + 125 * MINUTE,
            retry=False,
            resolution="1h",
        )
        self.assertTrue(self.market.calls)
        self.assertEqual(
            list(self.candles(exchange).values_list("timestamp", flat=True)),
            [start, start + HOUR],
        )
        # This tail was explicitly inspected. A subsequently corrected native
        # observation is collected by retry without refetching unchanged tails.
        last_open = start + 65 * MINUTE
        self.market.candles[ms(last_open)] = ("100", "105", "95", "102")
        self.market.calls.clear()
        self.collect(
            "exchange_candles",
            exchange,
            start + 45 * MINUTE,
            start + 125 * MINUTE,
            retry=False,
            resolution="1h",
        )
        self.assertFalse(self.market.calls)
        self.collect(
            "exchange_candles",
            exchange,
            start + 45 * MINUTE,
            start + 125 * MINUTE,
            retry=True,
            resolution="1h",
        )
        self.assertTrue(self.candles(exchange).filter(timestamp=last_open).exists())

    def test_native_gap_planning_handles_seconds_without_repeated_reads(self):
        start = START + 9 * HOUR + 30 * MINUTE
        for exchange in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(exchange=exchange):
                self.market.set_candles(start, 1, HOUR)
                self.market.candles[ms(start + pd.Timedelta(seconds=1))] = (
                    self.market.candles.pop(ms(start))
                )
                self.collect(
                    "exchange_candles",
                    exchange,
                    start,
                    start + 61 * MINUTE,
                    resolution="1h",
                )
                self.market.candles[ms(start + HOUR)] = ("100", "105", "95", "102")
                self.market.calls.clear()
                self.collect(
                    "exchange_candles",
                    exchange,
                    start + 45 * MINUTE,
                    start + 2 * HOUR,
                    resolution="1h",
                    retry=False,
                )
                self.assertTrue(self.market.calls)
                self.assertEqual(
                    list(self.candles(exchange).values_list("timestamp", flat=True)),
                    [start + pd.Timedelta(seconds=1), start + HOUR],
                )
                for _ in range(2):
                    self.market.calls.clear()
                    self.collect(
                        "exchange_candles",
                        exchange,
                        start,
                        start + 2 * HOUR,
                        resolution="1h",
                        retry=False,
                    )
                    self.assertFalse(self.market.calls)

    def test_predecessor_does_not_hide_a_completed_hour_after_a_phase_change(self):
        start = START + 10 * HOUR
        for exchange in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(exchange=exchange):
                self.market.set_candles(start - 59 * MINUTE, 1, HOUR)
                self.collect(
                    "exchange_candles",
                    exchange,
                    start - HOUR,
                    start + MINUTE,
                    resolution="1h",
                )
                self.market.candles[ms(start)] = ("100", "105", "95", "102")
                self.market.calls.clear()
                self.collect(
                    "exchange_candles",
                    exchange,
                    start,
                    start + HOUR,
                    retry=False,
                    resolution="1h",
                )
                self.assertTrue(self.market.calls)
                self.assertTrue(self.candles(exchange).filter(timestamp=start).exists())

    def test_complete_native_hours_across_a_minute_boundary_do_not_refetch(self):
        start = START + 9 * HOUR + 29 * MINUTE
        first = start + MINUTE - pd.Timedelta(seconds=1)
        for exchange in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(exchange=exchange):
                self.market.set_candles(first + pd.Timedelta(seconds=1), 3, HOUR)
                self.market.candles[ms(first)] = self.market.candles.pop(
                    ms(first + pd.Timedelta(seconds=1))
                )
                self.collect(
                    "exchange_candles",
                    exchange,
                    start,
                    start + 181 * MINUTE,
                    resolution="1h",
                )
                for _ in range(2):
                    self.market.calls.clear()
                    self.collect(
                        "exchange_candles",
                        exchange,
                        start,
                        start + 181 * MINUTE,
                        retry=False,
                        resolution="1h",
                    )
                    self.assertFalse(self.market.calls)

    def test_native_gap_planning_finds_an_interior_shifted_hour(self):
        start = START + 9 * HOUR + 30 * MINUTE
        for exchange in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(exchange=exchange):
                self.market.set_candles(start, 3, HOUR)
                missing = self.market.candles.pop(ms(start + HOUR))
                self.collect(
                    "exchange_candles",
                    exchange,
                    start,
                    start + 3 * HOUR,
                    resolution="1h",
                )
                self.assertEqual(self.candles(exchange).count(), 2)
                self.market.candles[ms(start + HOUR)] = missing
                self.market.calls.clear()
                self.collect(
                    "exchange_candles",
                    exchange,
                    start + 45 * MINUTE,
                    start + 125 * MINUTE,
                    resolution="1h",
                    retry=False,
                )
                self.assertTrue(self.market.calls)
                self.assertEqual(self.candles(exchange).count(), 3)
                self.market.calls.clear()
                self.collect(
                    "exchange_candles",
                    exchange,
                    start + 45 * MINUTE,
                    start + 125 * MINUTE,
                    resolution="1h",
                    retry=False,
                )
                self.assertFalse(self.market.calls)

    def test_extending_backfill_start_reads_the_new_partial_grid_interval(self):
        for exchange in PRODUCTS:
            with self.subTest(exchange=exchange):
                self._check_extended_start(exchange)

    def _check_extended_start(self, exchange):
        original = START + 10 * HOUR
        extended = original - 30 * MINUTE
        end = START + 12 * HOUR
        self.market.set_candles(original, 2, HOUR)
        self.collect(
            "exchange_candles", exchange, original, end, retry=False, resolution="1h"
        )
        self.market.candles[ms(extended)] = ("90", "105", "85", "100")
        self.market.calls.clear()
        self.collect(
            "exchange_candles", exchange, extended, end, retry=False, resolution="1h"
        )
        self.assertTrue(self.market.calls)
        self.assertEqual(
            list(self.candles(exchange).values_list("timestamp", flat=True)),
            [extended, original, original + HOUR],
        )
        self.market.calls.clear()
        self.collect(
            "exchange_candles", exchange, extended, end, retry=False, resolution="1h"
        )
        self.assertFalse(self.market.calls)

    def test_wide_gap_backfill_finds_shifted_predecessors_final_complete_bar(self):
        start = START + 9 * HOUR
        second = start + 2 * HOUR
        end = second + HOUR
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(venue=venue):
                seed = start - HOUR + MINUTE
                self.market.set_candles(seed, 3, HOUR)
                self.collect(
                    "exchange_candles", venue, seed, seed + 3 * HOUR, resolution="1h"
                )
                self.assertEqual(self.candles(venue).count(), 3)
                self.market.candles[ms(second)] = ("100", "105", "95", "102")
                self.market.calls.clear()
                self.collect(
                    "exchange_candles", venue, start, end, retry=False, resolution="1h"
                )
                wide = self.candles(venue).filter(timestamp=second).exists()
                calls = list(self.market.calls)
                self.collect(
                    "exchange_candles", venue, second, end, retry=False, resolution="1h"
                )
                self.assertTrue(self.candles(venue).filter(timestamp=second).exists())
                self.assertTrue(wide, f"broad backfill issued {len(calls)} reads")

    def test_shifted_bars_cover_clipped_window_without_refetching_forever(self):
        start = START + 9 * HOUR
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(venue=venue):
                seed = start
                self.market.set_candles(seed, 2, HOUR)
                self.collect(
                    "exchange_candles", venue, seed, seed + 2 * HOUR, resolution="1h"
                )
                self.assertEqual(self.candles(venue).count(), 2)
                reads = []
                for _ in range(2):
                    self.market.calls.clear()
                    self.collect(
                        "exchange_candles",
                        venue,
                        start + HOUR + 15 * MINUTE,
                        start + 2 * HOUR + 15 * MINUTE,
                        retry=False,
                        resolution="1h",
                    )
                    reads.append(len(self.market.calls))
                self.assertEqual(reads, [0, 0])

    def test_gap_before_already_stored_closing_bar(self):
        for venue in (Exchange.COINBASE, Exchange.BYBIT_LINEAR):
            with self.subTest(venue=venue):
                seed = START + 8 * HOUR + 2 * MINUTE
                self.market.set_candles(seed, 3, HOUR)
                self.market.candles[ms(START + 12 * HOUR)] = ("100", "105", "95", "102")
                self.collect(
                    "exchange_candles", venue, seed, seed + 5 * HOUR, resolution="1h"
                )
                self.assertEqual(self.candles(venue).count(), 4)
                missing = START + 11 * HOUR
                self.market.candles[ms(missing)] = ("100", "105", "95", "102")
                self.market.calls.clear()
                self.collect(
                    "exchange_candles",
                    venue,
                    START + 9 * HOUR,
                    START + 12 * HOUR + MINUTE,
                    retry=False,
                    resolution="1h",
                )
                broad = self.candles(venue).filter(timestamp=missing).exists()
                reads = len(self.market.calls)
                self.collect(
                    "exchange_candles",
                    venue,
                    missing,
                    missing + HOUR,
                    retry=False,
                    resolution="1h",
                )
                self.assertTrue(self.candles(venue).filter(timestamp=missing).exists())
                self.assertTrue(broad, f"broader run made {reads} reads")

    def test_resampled_clipped_tail_has_no_missing_completed_bucket(self):
        for venue in (Exchange.PHOENIX, Exchange.DERIBIT):
            with self.subTest(venue=venue):
                self.market.set_candles(START, 7)
                self.collect(
                    "exchange_candles",
                    venue,
                    START,
                    START + 7 * MINUTE,
                    resolution="2m",
                )
                self.assertEqual(self.candles(venue).count(), 3)
                reads = []
                for _ in range(2):
                    self.market.calls.clear()
                    self.collect(
                        "exchange_candles",
                        venue,
                        START,
                        START + 7 * MINUTE,
                        retry=False,
                        resolution="2m",
                    )
                    reads.append(len(self.market.calls))
                self.assertEqual(reads, [0, 0])
