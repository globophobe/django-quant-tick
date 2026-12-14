from decimal import Decimal
from unittest.mock import patch

import pandas as pd
import sentry_sdk
from sentry_sdk.integrations.logging import LoggingIntegration

from quant_tick.constants import Exchange

from .base import HOUR, MINUTE, PRODUCTS, START, CollectionRetryTestCase, ms


class CandleResponseTest(CollectionRetryTestCase):
    def test_inconsistent_ohlc_reaches_sentry_once_per_fetch_and_is_saved(self):
        prices = [
            ("-2", "0", "-2", "0"),
            ("100", "90", "110", "101"),
            ("106", "105", "95", "100"),
            ("100", "105", "95", "94"),
        ]
        candles = {ms(START + i * MINUTE): row for i, row in enumerate(prices)}
        self.market.candles = candles
        fields = ("open", "high", "low", "close")
        expected = [tuple(map(Decimal, row)) for row in prices]
        end = START + len(prices) * MINUTE
        events = []
        with (
            self.assertLogs("quant_tick.lib.candles", level="ERROR"),
            sentry_sdk.init(
                dsn="https://public@example.invalid/1",
                transport=events.append,
                default_integrations=False,
                integrations=[LoggingIntegration(level=None)],
            ),
        ):
            for venue, product in PRODUCTS.items():
                with self.subTest(venue=venue):
                    events.clear()
                    self.collect("exchange_candles", venue, START, end, retry=False)
                    self.assertEqual(
                        list(
                            self.candles(venue)
                            .order_by("timestamp")
                            .values_list(*fields)
                        ),
                        expected,
                    )
                    self.assertEqual(len(events), 1)
                    event = events[0]
                    self.assertEqual(event["level"], "error")
                    self.assertIn(f"{venue} {product}", event["logentry"]["formatted"])
                    self.assertEqual(event["extra"]["affected_candles"], 3)
                    example = event["extra"]["example_candle"]
                    at = ms(pd.Timestamp(example["timestamp"]))
                    self.assertIn(at, list(candles)[1:])
                    self.assertEqual(
                        tuple(Decimal(example[key]) for key in fields),
                        tuple(map(Decimal, candles[at])),
                    )

    def test_resampling_reports_native_ohlc_and_retry_survives_logging_failure(self):
        venue = Exchange.COINBASE
        self.market.set_candles(START, 2, HOUR)
        self.market.candles[ms(START)] = ("100", "101", "99", "105")
        self.market.candles[ms(START + HOUR)] = ("105", "110", "95", "102")
        end = START + 2 * HOUR
        with self.assertLogs("quant_tick.lib.candles", level="ERROR") as reports:
            self.collect_candle_window(venue, START, end, resolution="2h")
        self.assertEqual(len(reports.records), 1)
        self.assertIn("3600s", reports.output[0])
        example = reports.records[0].example_candle
        self.assertEqual(pd.Timestamp(example["timestamp"]), START)
        self.assertEqual(Decimal(example["close"]), 105)
        saved = self.candles(venue).values_list("open", "high", "low", "close")
        self.assertEqual(saved.get(), (100, 110, 95, 102))

        self.market.candles[ms(START + HOUR)] = ("105", "110", "95", "107")
        with patch(
            "quant_tick.lib.candles.logger.error", side_effect=RuntimeError("offline")
        ) as report:
            self.collect_candle_window(venue, START, end, retry=True, resolution="2h")
        report.assert_called_once()
        self.assertEqual(saved.get(), (100, 110, 95, 107))

    def test_weekly_backfill_keeps_native_monday_anchor(self):
        for exchange in (
            Exchange.BINANCE,
            Exchange.BINANCE_FUTURES,
            Exchange.BYBIT,
            Exchange.BYBIT_LINEAR,
            Exchange.BYBIT_INVERSE,
            Exchange.HYPERLIQUID,
        ):
            for retry in (False, True):
                with (
                    self.subTest(exchange=exchange, retry=retry),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                        return_value=START + 10 * 24 * HOUR,
                    ),
                ):
                    self.candles(exchange).delete()
                    self.market.set_candles(START, 2, 7 * 24 * HOUR)
                    self.collect(
                        "exchange_candles",
                        exchange,
                        START,
                        START + 10 * 24 * HOUR,
                        resolution="1w",
                        retry=retry,
                    )
                    self.assertEqual(
                        list(
                            self.candles(exchange).values_list("timestamp", flat=True)
                        ),
                        [START],
                    )

    def test_boolean_candle_timestamp_preserves_saved_window(self):
        bybit_page = {"list": [[False, "100", "110", "90", "101", "1", "100"]]}
        for exchange, path, response in (
            (
                Exchange.COINBASE,
                "quant_tick.exchanges.coinbase.candles.get_coinbase_api_response",
                [[False, 90, 110, 100, 101, 1]],
            ),
            (
                Exchange.PHOENIX,
                "quant_tick.exchanges.phoenix.candles.get_phoenix_response",
                [{"time": False}],
            ),
            *(
                (
                    exchange,
                    "quant_tick.exchanges.bybit.candles.get_bybit_candle_response",
                    bybit_page,
                )
                for exchange in (
                    Exchange.BYBIT,
                    Exchange.BYBIT_LINEAR,
                    Exchange.BYBIT_INVERSE,
                )
            ),
            (
                Exchange.DERIBIT,
                "quant_tick.exchanges.deribit.candles.get_deribit_candle_response",
                {
                    "status": "ok",
                    "ticks": [False],
                    "open": [100],
                    "high": [110],
                    "low": [90],
                    "close": [101],
                    "cost": [100],
                    "volume": [1],
                },
            ),
            (
                Exchange.HYPERLIQUID,
                "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                [{"t": False, "o": "100", "h": "110", "l": "90", "c": "101", "v": "1"}],
            ),
        ):
            with self.subTest(exchange=exchange):
                self.market.set_candles(START, 6)
                self.collect("exchange_candles", exchange, START, START + 6 * MINUTE)
                before = list(self.candles(exchange).values())
                with (
                    patch(path, return_value=response),
                    self.assertRaisesRegex(TypeError, "timestamp"),
                ):
                    self.collect(
                        "exchange_candles", exchange, START, START + 6 * MINUTE
                    )
                self.assertEqual(list(self.candles(exchange).values()), before)

    def test_hyperliquid_trade_count_cannot_coerce_boolean_or_fractional_values(self):
        exchange = Exchange.HYPERLIQUID
        self.market.set_candles(START, 1)
        self.collect("exchange_candles", exchange, START, START + MINUTE)
        before = list(self.candles(exchange).values())
        row = {"t": ms(START), "o": "100", "h": "105", "l": "95", "c": "102", "v": "0"}
        for count in (False, 0.5):
            with (
                self.subTest(count=count),
                patch(
                    "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                    return_value=[{**row, "n": count}],
                ),
            ):
                with self.assertRaisesRegex((TypeError, ValueError), "trade count"):
                    self.collect("exchange_candles", exchange, START, START + MINUTE)
                self.assertEqual(list(self.candles(exchange).values()), before)

        for count in (0, 1):
            with patch(
                "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                return_value=[{**row, "n": count}],
            ):
                self.collect("exchange_candles", exchange, START, START + MINUTE)
                self.assertEqual(
                    self.candles(exchange).get().json_data["trades"], count
                )

    def test_unrelated_candle_responses_preserve_saved_history(self):
        for exchange in (
            Exchange.DERIBIT,
            Exchange.PHOENIX,
            Exchange.HYPERLIQUID,
            Exchange.BINANCE,
            Exchange.BINANCE_FUTURES,
        ):
            with self.subTest(exchange=exchange):
                self.market.set_candles(START, 2)
                self.collect("exchange_candles", exchange, START, START + 2 * MINUTE)
                before = list(self.candles(exchange).values())
                original = self.market.choose

                def outside(lo, hi, key, exchange=exchange, original=original):
                    shift = -24 * HOUR if exchange == Exchange.DERIBIT else 24 * HOUR
                    return [
                        (ts + int(shift.total_seconds() * 1000), *values)
                        for ts, *values in original(ms(START), ms(START + MINUTE), key)
                    ]

                with (
                    patch.object(self.market, "choose", side_effect=outside),
                    self.assertRaises(ValueError),
                ):
                    self.collect(
                        "exchange_candles", exchange, START, START + 2 * MINUTE
                    )
                self.assertEqual(list(self.candles(exchange).values()), before)

    def test_boolean_bybit_success_code_preserves_saved_candles(self):
        exchange = Exchange.BYBIT_LINEAR
        self.market.set_candles(START, 2)
        self.collect("exchange_candles", exchange, START, START + 2 * MINUTE)
        before = list(self.candles(exchange).values())
        response = self.market.reply(
            "GET",
            "https://bybit.test/kline",
            {"retCode": False, "result": {"list": []}},
        )
        with patch("httpx2.get", return_value=response), self.assertRaises(TypeError):
            self.collect("exchange_candles", exchange, START, START + 2 * MINUTE)
        self.assertEqual(list(self.candles(exchange).values()), before)

    def test_deribit_columns_must_be_arrays_before_replacing_candles(self):
        exchange = Exchange.DERIBIT
        self.market.set_candles(START, 2)
        self.collect("exchange_candles", exchange, START, START + 2 * MINUTE)
        before = list(self.candles(exchange).values())
        malformed = {
            "status": "ok",
            "ticks": [ms(START), ms(START + MINUTE)],
            "open": "98",
            **{
                key: ["100", "100"]
                for key in ("high", "low", "close", "volume", "cost")
            },
        }
        for response in (
            malformed,
            None,
            {
                **malformed,
                "open": ["100", "100"],
                "ticks": [ms(START + 3 * MINUTE), ms(START + 4 * MINUTE)],
            },
        ):
            with (
                self.subTest(response=response),
                patch(
                    "quant_tick.exchanges.deribit.candles.get_deribit_candle_response",
                    return_value=response,
                ),
            ):
                with self.assertRaises((TypeError, ValueError)):
                    self.collect(
                        "exchange_candles", exchange, START, START + 2 * MINUTE
                    )
                self.assertEqual(list(self.candles(exchange).values()), before)

    def test_deribit_two_day_candles_use_midnight_aligned_source(self):
        def response(symbol, start_ms, end_ms, resolution):
            times = [
                START + offset * HOUR
                for offset in ((8, 32) if resolution == "1D" else (0, 12, 24, 36))
            ]
            return {
                "status": "ok",
                "ticks": [ms(t) for t in times],
                **{
                    key: [value] * len(times)
                    for key, value in {
                        "open": "100",
                        "high": "110",
                        "low": "90",
                        "close": "101",
                        "volume": "1",
                        "cost": "100",
                    }.items()
                },
            }

        with patch(
            "quant_tick.exchanges.deribit.candles.get_deribit_candle_response",
            side_effect=response,
        ) as request:
            self.collect(
                "exchange_candles",
                Exchange.DERIBIT,
                START,
                START + 48 * HOUR,
                resolution="2d",
                retry=False,
            )
        self.assertEqual(request.call_args.args[-1], "720")
        candle = self.candles(Exchange.DERIBIT).get()
        self.assertEqual(candle.timestamp, START)
        self.assertEqual(candle.notional, 4)

    def test_malformed_candle_response_preserves_saved_window(self):
        for exchange in (
            Exchange.BYBIT,
            Exchange.BYBIT_LINEAR,
            Exchange.BYBIT_INVERSE,
            Exchange.COINBASE,
            Exchange.HYPERLIQUID,
            Exchange.PHOENIX,
        ):
            with self.subTest(exchange=exchange):
                self.market.set_candles(START, 6)
                self.collect("exchange_candles", exchange, START, START + 6 * MINUTE)
                before = list(self.candles(exchange).values())
                self.assertEqual(len(before), 6)
                self.market.envelope = True
                with self.assertRaisesRegex(TypeError, "list"):
                    self.collect(
                        "exchange_candles", exchange, START, START + 6 * MINUTE
                    )
                self.assertEqual(list(self.candles(exchange).values()), before)

    def test_candle_market_mismatch_preserves_saved_window(self):
        for exchange in (
            Exchange.BYBIT,
            Exchange.BYBIT_LINEAR,
            Exchange.BYBIT_INVERSE,
            Exchange.HYPERLIQUID,
        ):
            with self.subTest(exchange=exchange):
                self.market.set_candles(START, 6)
                self.collect("exchange_candles", exchange, START, START + 6 * MINUTE)
                before = list(self.candles(exchange).values())
                self.market.identity = "ETH"
                with self.assertRaisesRegex(ValueError, "unexpected market"):
                    self.collect(
                        "exchange_candles", exchange, START, START + 6 * MINUTE
                    )
                self.assertEqual(list(self.candles(exchange).values()), before)

    def test_deribit_daily_candle_is_saved_at_its_0800_close(self):
        exchange = Exchange.DERIBIT
        start = START + 8 * HOUR
        self.market.set_candles(start, 2, 24 * HOUR)
        for retry in (False, True):
            with self.subTest(retry=retry):
                self.collect(
                    "exchange_candles",
                    exchange,
                    start,
                    start + 24 * HOUR,
                    resolution="1d",
                    retry=retry,
                )
                self.assertEqual(
                    list(self.candles(exchange).values_list("timestamp", flat=True)),
                    [start],
                )
        self.market.calls.clear()
        self.collect(
            "exchange_candles",
            exchange,
            START,
            start + 24 * HOUR,
            resolution="1d",
            retry=False,
        )
        # Extending the requested prefix now checks for native opens there too.
        self.assertTrue(self.market.calls)
        self.assertEqual(self.candles(exchange).get().timestamp, start)

    def test_phoenix_decodes_text_counts_before_resampling(self):
        venue = Exchange.PHOENIX
        self.market.set_candles(START, 2)
        self.collect(
            "exchange_candles", venue, START, START + 2 * MINUTE, resolution="2m"
        )
        self.assertEqual(self.candles(venue).get().json_data["trades"], 10)

        def wire(url, **kwargs):
            rows = self.market.get(url, **kwargs).json()
            for row in rows:
                row["tradeCount"] = "5"
            return self.market.reply("GET", url, rows)

        with patch("httpx2.get", side_effect=wire):
            self.collect(
                "exchange_candles",
                venue,
                START,
                START + 2 * MINUTE,
                resolution="2m",
            )
        self.assertEqual(self.candles(venue).get().json_data["trades"], 10)
