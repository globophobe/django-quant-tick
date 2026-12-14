from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import httpx2

from quant_tick.constants import Exchange

from .base import HOUR, MINUTE, START, CollectionRetryTestCase, ms


class CandlePaginationTest(CollectionRetryTestCase):
    def test_coinbase_retry_fetches_older_pages_after_sparse_or_empty_page(self):
        exchange = Exchange.COINBASE
        self.market.set_candles(START, 600)
        self.collect("exchange_candles", exchange, START, START + 10 * HOUR)
        self.assertEqual(self.candles(exchange).count(), 600)
        for available in (599, 300):
            with self.subTest(available=available):
                self.market.set_candles(START, available)
                self.collect("exchange_candles", exchange, START, START + 10 * HOUR)
                self.assertEqual(self.candles(exchange).count(), available)
                self.assertEqual(
                    self.candles(exchange)
                    .filter(timestamp__lt=START + 5 * HOUR)
                    .count(),
                    300,
                )
                self.assertEqual(len(self.market.calls), 2)

        self.market.set_candles(START, 600)
        original = ms(START + 299 * MINUTE)
        shifted = original + 30_000
        self.market.candles[shifted] = self.market.candles.pop(original)
        self.collect("exchange_candles", exchange, START, START + 10 * HOUR)
        self.assertEqual(self.candles(exchange).count(), 600)
        self.assertTrue(
            self.candles(exchange)
            .filter(timestamp=START + 299 * MINUTE + MINUTE / 2)
            .exists()
        )

        # A native open just before the boundary puts 301 rows in the older page.
        self.market.set_candles(START, 600)
        original = ms(START + 300 * MINUTE)
        self.market.candles[original - 1000] = self.market.candles.pop(original)
        self.collect("exchange_candles", exchange, START, START + 10 * HOUR)
        self.assertEqual(self.candles(exchange).count(), 600)
        self.assertTrue(self.candles(exchange).filter(timestamp=START).exists())
        self.assertEqual(len(self.market.calls), 3)

    def test_bybit_bad_continuation_preserves_saved_history(self):
        end = START + 1002 * MINUTE
        for exchange in (Exchange.BYBIT, Exchange.BYBIT_LINEAR, Exchange.BYBIT_INVERSE):
            self.market.set_candles(START, 1002)
            self.collect("exchange_candles", exchange, START, end)
            before = list(self.candles(exchange).values())
            self.assertEqual(len(before), 1002)

            def page(times):
                return {
                    "list": [
                        [str(ms(at)), "100", "105", "95", "102", "3", "306"]
                        for at in times
                    ]
                }

            first = page([START + i * MINUTE for i in range(1001, 1, -1)])
            for outside in (
                [START - MINUTE],
                [START + 2 * MINUTE],
                [START + 2 * MINUTE, START - MINUTE],
                [START + 1003 * MINUTE, START + MINUTE, START - MINUTE],
            ):
                with (
                    self.subTest(exchange=exchange, outside=outside),
                    patch(
                        "quant_tick.exchanges.bybit.candles.get_bybit_candle_response",
                        side_effect=[first, page(outside)],
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "pagination|window"):
                        self.collect("exchange_candles", exchange, START, end)
                    self.assertEqual(list(self.candles(exchange).values()), before)

    def test_coinbase_stale_continuation_cannot_replace_saved_window(self):
        exchange = Exchange.COINBASE
        self.market.set_candles(START, 300)
        self.market.candles[ms(START + 150 * MINUTE + MINUTE / 2)] = (
            "100",
            "105",
            "95",
            "102",
        )
        self.collect("exchange_candles", exchange, START, START + 5 * HOUR)
        before = list(self.candles(exchange).values())
        self.assertEqual(len(before), 301)
        full = [
            [ts / 1000, 95, 105, 100, 102, 3]
            for ts in sorted(self.market.candles, reverse=True)
            if ts > ms(START)
        ]
        stale = [int((START + 2 * MINUTE).timestamp()), 95, 105, 100, 102, 3]
        older = [int((START - MINUTE).timestamp()), 95, 105, 100, 102, 3]
        for continuation in ([stale], [stale, older]):
            with (
                self.subTest(continuation=continuation),
                patch(
                    "quant_tick.exchanges.coinbase.candles.get_coinbase_api_response",
                    side_effect=[full, continuation],
                ) as request,
                self.assertRaisesRegex(ValueError, "did not move backward"),
            ):
                self.collect("exchange_candles", exchange, START, START + 5 * HOUR)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(list(self.candles(exchange).values()), before)

    def test_binance_continuation_page_above_its_own_cursor_preserves_saved_rows(self):
        start = START
        end = start + 1003 * MINUTE
        for venue in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
            with self.subTest(venue=venue):
                self.market.set_candles(start, 1003)
                self.market.candles.pop(ms(start + 10 * MINUTE))
                self.collect("exchange_candles", venue, start, end, resolution="1m")
                saved = set(self.candles(venue).values_list("timestamp", flat=True))
                self.assertEqual(len(saved), 1002)
                seen = []

                def response(url, *, seen=seen, **kwargs):
                    cutoff = int(dict(parse_qsl(urlsplit(url).query))["endTime"])
                    seen.append(cutoff)
                    if len(seen) == 1:
                        return self.market.get(url, **kwargs)
                    self.assertEqual(cutoff, ms(start + 2 * MINUTE) - 1)
                    late = start + 10 * MINUTE
                    return self.market.reply(
                        "GET", url, [[ms(late), "100", "105", "95", "102", "3"]]
                    )

                with (
                    patch("httpx2.get", side_effect=response),
                    self.assertRaisesRegex(ValueError, "requested cutoff"),
                ):
                    self.collect("exchange_candles", venue, start, end, resolution="1m")
                self.assertEqual(len(seen), 2)
                current = set(self.candles(venue).values_list("timestamp", flat=True))
                self.assertEqual((saved - current, current - saved), (set(), set()))

    def test_binance_retry_keeps_bars_with_undecodable_open(self):
        for venue in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
            for invalid in [None, ""]:
                with self.subTest(venue=venue, invalid=invalid):
                    self.market.set_candles(START, 2)
                    end = START + 2 * MINUTE
                    self.collect("exchange_candles", venue, START, end, resolution="1m")
                    self.assertEqual(self.candles(venue).count(), 2)

                    def wire(url, *, invalid=invalid, **kwargs):
                        rows = self.market.get(url, **kwargs).json()
                        rows[-1][0] = invalid
                        return self.market.reply("GET", url, rows)

                    with (
                        patch("httpx2.get", side_effect=wire),
                        self.assertRaisesRegex(ValueError, "timestamp is missing"),
                    ):
                        self.collect(
                            "exchange_candles", venue, START, end, resolution="1m"
                        )
                    self.assertEqual(self.candles(venue).count(), 2)

    def test_binance_out_of_order_pages_preserve_saved_history(self):
        for venue in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
            with self.subTest(venue=venue):
                self.market.set_candles(START, 4)
                end = START + 4 * MINUTE
                self.collect("exchange_candles", venue, START, end, resolution="1m")

                def wire(url, **kwargs):
                    rows = self.market.get(url, **kwargs).json()
                    return self.market.reply("GET", url, [rows[0], rows[3], rows[1]])

                with (
                    patch("httpx2.get", side_effect=wire),
                    self.assertRaisesRegex(ValueError, "order"),
                ):
                    self.collect("exchange_candles", venue, START, end, resolution="1m")
                self.assertEqual(self.candles(venue).count(), 4)

    def test_binance_old_price_does_not_block_an_in_window_correction(self):
        for venue in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
            with self.subTest(venue=venue):
                self.market.set_candles(START - MINUTE, 2)
                self.collect(
                    "exchange_candles", venue, START, START + MINUTE, resolution="1m"
                )

                def wire(url, **kwargs):
                    rows = self.market.get(url, **kwargs).json()
                    rows[0][1] = "not-a-price"
                    rows[1][4] = "150"
                    return self.market.reply("GET", url, rows)

                with patch("httpx2.get", side_effect=wire):
                    self.collect(
                        "exchange_candles",
                        venue,
                        START,
                        START + MINUTE,
                        resolution="1m",
                    )
                self.assertEqual(self.candles(venue).get().close, 150)

    def test_binance_short_outside_range(self):
        for v in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
            with self.subTest(v=v):
                self.market.set_candles(START, 2)
                self.collect_candle_window(v, START, START + 2 * MINUTE, True, "1m")
                self.market.candles[ms(START + MINUTE)] = ("100", "105", "95", "104")

                def old_incomplete(url, **kw):
                    rows = self.market.get(url, **kw).json()
                    rows[0] = rows[0][:5]
                    return self.market.reply("GET", url, rows)

                err = None
                try:
                    with patch.object(httpx2, "get", side_effect=old_incomplete):
                        self.collect_candle_window(
                            v, START + MINUTE, START + 2 * MINUTE, True, "1m"
                        )
                except ValueError as e:
                    err = str(e)
                self.assertEqual(
                    (err, self.candles(v).get(timestamp=START + MINUTE).close),
                    (None, 104),
                )
