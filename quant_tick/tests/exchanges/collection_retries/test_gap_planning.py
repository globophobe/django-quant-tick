from unittest.mock import patch

import pandas as pd
import time_machine
from django.urls import reverse

from quant_tick.constants import Exchange
from quant_tick.models import TaskState

from .base import HOUR, MINUTE, PRODUCTS, START, CollectionRetryTestCase, ms

RESAMPLED_8H_SOURCES = {
    Exchange.PHOENIX: 4,
    Exchange.BYBIT_LINEAR: 4,
    Exchange.DERIBIT: 2,
    Exchange.COINBASE: 1,
}


class ScheduledExchangeDataTest(CollectionRetryTestCase):
    boundary = START + 16 * HOUR

    def schedule(self, venue, at):
        with (
            time_machine.travel(at + pd.Timedelta(seconds=5), tick=False),
            patch(
                "quant_tick.views.fetch_exchange_data.enabled_perpetual_stats_exchanges",
                return_value=(),
            ),
        ):
            query = {"exchange": venue, "time_ago": "7d"}
            return self.client.get(reverse("fetch_exchange_data"), query).json()

    def start_collection(self, venue):
        symbol = self.symbols[venue]
        symbol.exchange_candle_resolution = "8h"
        symbol.save()
        interval = 4 * HOUR if venue == Exchange.PHOENIX else 8 * HOUR
        start = START - 7 * 24 * HOUR
        self.market.set_candles(start, (self.boundary - start) // interval, interval)
        self.market.settlements = [
            ms(start + i * HOUR) for i in range((self.boundary - start) // HOUR)
        ]
        self.assertTrue(self.schedule(venue, self.boundary - MINUTE)["ok"])
        self.assertEqual(
            self.rates(venue).latest("timestamp").timestamp, self.boundary - HOUR
        )
        self.assertEqual(self.candles(venue).latest("timestamp").timestamp, START)

    def assert_recovered(self, venue):
        result = self.schedule(venue, self.boundary + 10 * MINUTE)
        self.assertEqual((result["funding"], result["exchange_candles"]), (1, 1))
        self.assertEqual(self.rates(venue).latest("timestamp").timestamp, self.boundary)
        self.assertEqual(
            self.candles(venue).latest("timestamp").timestamp, self.boundary - 8 * HOUR
        )
        states = TaskState.objects.filter(exchange=venue)
        self.assertFalse(
            states.exclude(recent_error_count=0, next_fetch_at=None).exists()
        )

    def test_malformed_funding_does_not_block_completed_candles(self):
        for venue, helper in (
            (Exchange.PHOENIX, "phoenix.funding.get_phoenix_response"),
            (
                Exchange.HYPERLIQUID,
                "hyperliquid.funding.get_hyperliquid_funding_response",
            ),
        ):
            with self.subTest(venue=venue):
                self.start_collection(venue)
                with (
                    patch(
                        "quant_tick.exchanges." + helper,
                        return_value={"error": "bad response"},
                    ),
                    self.assertLogs(
                        "quant_tick.views.fetch_exchange_data", level="ERROR"
                    ) as logs,
                ):
                    result = self.schedule(venue, self.boundary)
                self.assertFalse(result["ok"])
                self.assertEqual(result["failed"], 1)
                self.assertEqual(result["exchange_candles"], 1)
                self.assertEqual(
                    self.candles(venue).latest("timestamp").timestamp,
                    self.boundary - 8 * HOUR,
                )
                self.assertIn("fetch_funding", logs.records[0].getMessage())
                self.assertIs(logs.records[0].exc_info[0], TypeError)

                self.market.settlements.append(ms(self.boundary))
                later = self.schedule(venue, self.boundary + MINUTE)
                self.assertEqual((later["skipped"], later["exchange_candles"]), (1, 1))
                self.assertFalse(
                    self.rates(venue).filter(timestamp=self.boundary).exists()
                )
                self.assert_recovered(venue)

    def test_malformed_candles_do_not_block_delayed_funding(self):
        for venue in (Exchange.PHOENIX, Exchange.HYPERLIQUID):
            with self.subTest(venue=venue):
                self.start_collection(venue)
                self.market.envelope = True
                with self.assertLogs(
                    "quant_tick.views.fetch_exchange_data", level="ERROR"
                ) as logs:
                    result = self.schedule(venue, self.boundary)
                self.assertFalse(result["ok"])
                self.assertEqual((result["failed"], result["funding"]), (1, 1))
                self.assertIn("fetch_exchange_candles", logs.records[0].getMessage())
                self.assertIsNotNone(logs.records[0].exc_info)
                self.assertFalse(
                    self.rates(venue).filter(timestamp=self.boundary).exists()
                )

                self.market.envelope = False
                self.market.settlements.append(ms(self.boundary))
                later = self.schedule(venue, self.boundary + MINUTE)
                self.assertEqual((later["skipped"], later["funding"]), (1, 1))
                self.assertTrue(
                    self.rates(venue).filter(timestamp=self.boundary).exists()
                )
                self.assertEqual(
                    self.candles(venue).latest("timestamp").timestamp, START
                )
                self.assert_recovered(venue)


class CandleGapPlanningTest(CollectionRetryTestCase):
    def test_scheduled_collection_recovers_a_late_source_on_the_next_run(self):
        end = START + 16 * HOUR
        opening = end - 8 * HOUR
        view = "quant_tick.views.fetch_exchange_data"

        def run_at(venue, at):
            self.market.calls.clear()
            with time_machine.travel(at, tick=False):
                query = {"exchange": venue, "time_ago": "7d"}
                response = self.client.get(reverse("fetch_exchange_data"), query)
            self.assertTrue(response.json()["ok"])
            self.assertEqual(response.json()["exchange_candles"], 1)

        for venue, hours in RESAMPLED_8H_SOURCES.items():
            with (
                self.subTest(venue=venue),
                patch(view + ".fetch_symbol_funding"),
                patch(view + ".enabled_perpetual_stats_exchanges", return_value=set()),
            ):
                symbol = self.symbols[venue]
                symbol.exchange_candle_resolution = "8h"
                symbol.save()
                start = START - 7 * 24 * HOUR
                self.market.set_candles(
                    start, (end - start) // (hours * HOUR), hours * HOUR
                )
                delayed = ms(end - hours * HOUR)
                last = self.market.candles.pop(delayed)
                run_at(venue, end)
                self.assertEqual(len(self.market.calls), 1)
                self.assertFalse(self.candles(venue).filter(timestamp=opening).exists())
                neighbor = self.candles(venue).latest("timestamp")

                self.market.candles[delayed] = last
                run_at(venue, end + MINUTE)
                self.assertEqual(len(self.market.calls), 1)
                self.assertEqual(
                    self.candles(venue).latest("timestamp").timestamp, opening
                )
                self.assertTrue(self.candles(venue).filter(pk=neighbor.pk).exists())
                run_at(venue, end + 2 * MINUTE)
                self.assertEqual(self.market.calls, [])

    def test_retry_replaces_only_fully_reconstructed_candles(self):
        end = START + 24 * HOUR
        for venue, hours in RESAMPLED_8H_SOURCES.items():
            with self.subTest(venue=venue):
                self.market.set_candles(START, 24 // hours, hours * HOUR)
                self.collect_candle_window(venue, START, end, resolution="8h")
                original = list(self.candles(venue).values())
                self.market.candles.pop(ms(START))
                self.market.candles[ms(START + 16 * HOUR)] = ("103", "105", "95", "102")
                for hour in range(8, 16, hours):
                    self.market.candles.pop(ms(START + hour * HOUR))
                self.collect_candle_window(
                    venue, START, end, retry=True, resolution="8h"
                )
                saved = list(self.candles(venue).values())
                self.assertEqual(saved[:2], original[:2])
                self.assertEqual(saved[2]["open"], 103)

                self.market.candles.clear()
                self.collect_candle_window(
                    venue, START, end, retry=True, resolution="8h"
                )
                self.assertEqual(list(self.candles(venue).values()), saved)

    def test_old_fetch_marker_cannot_hide_missing_resampled_opens(self):
        venue = Exchange.PHOENIX
        end = START + 24 * HOUR
        self.market.set_candles(START, 6, 4 * HOUR)
        self.collect_candle_window(
            venue, START + 8 * HOUR, end - 8 * HOUR, resolution="8h"
        )
        middle = self.candles(venue).get()
        middle.json_data.update(
            _fetched_from=START.isoformat(), _fetched_until=end.isoformat()
        )
        middle.save()
        self.collect_candle_window(venue, START, end, resolution="8h")
        self.assertEqual(
            list(self.candles(venue).values_list("timestamp", flat=True)),
            [START, START + 8 * HOUR, START + 16 * HOUR],
        )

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
