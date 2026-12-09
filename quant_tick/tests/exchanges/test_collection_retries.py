from contextlib import ExitStack
from decimal import Decimal
from io import StringIO
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import httpx2
import pandas as pd
import sentry_sdk
from django.core.management import call_command
from django.test import TestCase
from sentry_sdk.integrations.logging import LoggingIntegration

from quant_tick.constants import Exchange, SymbolType
from quant_tick.exchanges.hyperliquid.constants import INTERVAL_MILLIS
from quant_tick.models import ExchangeCandleData, FundingData

from ..base import BaseSymbolTest

MINUTE = pd.Timedelta("1min")
HOUR = pd.Timedelta("1h")
START = pd.Timestamp("2026-01-05T00:00Z")
PRODUCTS = {
    Exchange.BINANCE: "BTCUSDT",
    Exchange.BINANCE_FUTURES: "BTCUSDT",
    Exchange.BYBIT: "BTCUSDT",
    Exchange.BYBIT_LINEAR: "BTCUSDT",
    Exchange.BYBIT_INVERSE: "BTCUSD",
    Exchange.COINBASE: "BTC-USD",
    Exchange.DERIBIT: "BTC-PERPETUAL",
    Exchange.HYPERLIQUID: "BTC",
    Exchange.PHOENIX: "BTC",
}
PERPETUALS = set(PRODUCTS) - {Exchange.BINANCE, Exchange.BYBIT, Exchange.COINBASE}


def ms(timestamp):
    return int(timestamp.timestamp() * 1000)


class Market:
    def __init__(self):
        self.candles = {}
        self.settlements = []
        self.calls = []
        self.identity = None
        self.envelope = False

    def set_candles(self, start, count, step=MINUTE):
        self.candles = {
            ms(start + i * step): ("100", "105", "95", "102") for i in range(count)
        }
        self.calls = []
        self.identity = None
        self.envelope = False

    def choose(self, lo, hi, key):
        self.calls.append((key, lo, hi))
        return [
            (ts, *ohlc) for ts, ohlc in sorted(self.candles.items()) if lo <= ts <= hi
        ]

    def fund_times(self, lo, hi):
        return [x for x in self.settlements if int(lo) <= x <= int(hi)]

    def reply(self, verb, url, payload):
        return httpx2.Response(200, request=httpx2.Request(verb, url), json=payload)

    def get(self, url, **kwargs):
        parsed = urlsplit(url)
        p = dict(parse_qsl(parsed.query))
        p.update(kwargs.get("params", {}))
        path = parsed.path

        def bybit(result):
            return {"retCode": 0, "retMsg": "OK", "result": result}

        if path.endswith("/klines"):
            bars = self.choose(0, int(p["endTime"]), path)[-int(p["limit"]) :]
            wire = [[ts, o, h, l, c, "3"] for ts, o, h, l, c in bars]
        elif path.endswith("/market/kline"):
            bars = self.choose(int(p["start"]), int(p["end"]), path)
            wire = bybit(
                {}
                if self.envelope
                else {
                    "symbol": self.identity or p["symbol"],
                    "category": p["category"],
                    "list": [
                        [str(ts), o, h, l, c, "3", "306"]
                        for ts, o, h, l, c in reversed(bars)
                    ][: int(p["limit"])],
                }
            )
        elif path.startswith("/products/") and path.endswith("/candles"):
            lo = ms(pd.to_datetime(p["start"], utc=True))
            hi = ms(pd.to_datetime(p["end"], utc=True))
            bars = self.choose(lo, hi, path)
            wire = (
                {}
                if self.envelope
                else [
                    [ts // 1000, float(l), float(h), float(o), float(c), 3]
                    for ts, o, h, l, c in list(reversed(bars))[:300]
                ]
            )
        elif path.endswith("/get_tradingview_chart_data"):
            bars = self.choose(int(p["start_timestamp"]), int(p["end_timestamp"]), path)
            result = (
                {"status": "no_data"}
                if not bars
                else {
                    "status": "ok",
                    "ticks": [x[0] for x in bars],
                    "open": [x[1] for x in bars],
                    "high": [x[2] for x in bars],
                    "low": [x[3] for x in bars],
                    "close": [x[4] for x in bars],
                    "volume": [3] * len(bars),
                    "cost": [306] * len(bars),
                }
            )
            wire = {"jsonrpc": "2.0", "result": result}
        elif path.startswith("/v1/candles/"):
            bars = self.choose(int(p["startTime"]), int(p["endTime"]), path)
            wire = (
                {}
                if self.envelope
                else [
                    {
                        "time": ts,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": "3",
                        "volumeQuote": "306",
                        "markOpen": o,
                        "markHigh": h,
                        "markLow": l,
                        "markClose": c,
                        "tradeCount": 5,
                        "externalSource": False,
                    }
                    for ts, o, h, l, c in bars
                ]
            )
        elif path.endswith("/fundingInfo"):
            wire = [{"symbol": "BTCUSDT", "fundingIntervalHours": 8}]
        elif path.endswith("/market/instruments-info"):
            wire = bybit(
                {
                    "category": p["category"],
                    "list": [{"symbol": p["symbol"], "fundingInterval": "480"}],
                }
            )
        elif path.endswith("/fundingRate"):
            wire = [
                {
                    "symbol": self.identity or p["symbol"],
                    "fundingTime": ts,
                    "fundingRate": "0.002",
                    "markPrice": "100",
                }
                for ts in self.fund_times(p["startTime"], p["endTime"])
            ]
        elif path.endswith("/market/funding/history"):
            wire = bybit(
                {
                    "category": p["category"],
                    "list": [
                        {
                            "symbol": self.identity or p["symbol"],
                            "fundingRateTimestamp": str(ts),
                            "fundingRate": "0.002",
                        }
                        for ts in reversed(
                            self.fund_times(p["startTime"], p["endTime"])
                        )
                    ],
                }
            )
        elif path.endswith("/get_funding_rate_history"):
            wire = {
                "jsonrpc": "2.0",
                "result": [
                    {
                        "timestamp": ts,
                        "interest_1h": 0.002,
                        "interest_8h": 0.016,
                        "index_price": 100,
                        "prev_index_price": 100,
                    }
                    for ts in self.fund_times(
                        p["start_timestamp"] + 1, p["end_timestamp"]
                    )
                ],
            }
        elif path.startswith("/v1/funding/"):
            wire = {
                "symbol": self.identity or path.split("/")[3],
                "rates": [
                    {"timestamp": ts // 1000, "fundingRatePercentage": "0.2"}
                    for ts in self.fund_times(p["startTime"], p["endTime"])
                ],
            }
        else:
            raise AssertionError((url, p))
        return self.reply("GET", url, wire)

    def post(self, url, **kwargs):
        p = kwargs["json"]
        if p["type"] == "candleSnapshot":
            r = p["req"]
            bars = self.choose(r["startTime"], r["endTime"], p["type"])
            wire = (
                {}
                if self.envelope
                else [
                    {
                        "t": ts,
                        "T": ts + INTERVAL_MILLIS[r["interval"]] - 1,
                        "s": self.identity or r["coin"],
                        "i": r["interval"],
                        "o": o,
                        "h": h,
                        "l": l,
                        "c": c,
                        "v": "3",
                        "n": 5,
                    }
                    for ts, o, h, l, c in bars
                ]
            )
        elif p["type"] == "fundingHistory":
            wire = [
                {
                    "time": ts,
                    "coin": self.identity or p["coin"],
                    "fundingRate": "0.002",
                    "premium": "0.001",
                }
                for ts in self.fund_times(p["startTime"], p["endTime"])
            ]
        else:
            raise AssertionError((url, p))
        return self.reply("POST", url, wire)


class CollectionRetryTest(BaseSymbolTest, TestCase):
    def setUp(self):
        self.market = Market()
        self.symbols = {
            exchange: self.get_symbol(
                exchange=exchange,
                api_symbol=product,
                exchange_candle_resolution="1m",
                symbol_type=SymbolType.PERPETUAL
                if exchange in PERPETUALS
                else SymbolType.SPOT,
            )
            for exchange, product in PRODUCTS.items()
        }
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.object(httpx2, "get", side_effect=self.market.get))
        stack.enter_context(patch.object(httpx2, "post", side_effect=self.market.post))
        stack.enter_context(patch("time.sleep"))
        stack.enter_context(
            patch(
                "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                return_value=START + 24 * HOUR,
            )
        )

    def collect(self, command, exchange, start, end, *, retry=True, **kwargs):
        call_command(
            command,
            code_name=[self.symbols[exchange].code_name],
            date_from=start.strftime("%Y-%m-%d"),
            time_from=start.strftime("%H:%M"),
            date_to=end.strftime("%Y-%m-%d"),
            time_to=end.strftime("%H:%M"),
            retry=retry,
            stdout=StringIO(),
            **kwargs,
        )

    def candles(self, exchange):
        return ExchangeCandleData.objects.filter(symbol=self.symbols[exchange])

    def rates(self, exchange):
        return FundingData.objects.filter(symbol=self.symbols[exchange])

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

    def test_boolean_funding_timestamps_preserve_saved_rates(self):
        boundary = START + 8 * HOUR
        for exchange, module, helper, field, row in (
            (
                Exchange.BINANCE_FUTURES,
                "binance_futures",
                "get_binance_funding_response",
                "fundingTime",
                {"symbol": "BTCUSDT", "fundingRate": "0.002"},
            ),
            (
                Exchange.BYBIT_LINEAR,
                "bybit",
                "get_bybit_funding_response",
                "fundingRateTimestamp",
                {"symbol": "BTCUSDT", "fundingRate": "0.002"},
            ),
            (
                Exchange.BYBIT_INVERSE,
                "bybit",
                "get_bybit_funding_response",
                "fundingRateTimestamp",
                {"symbol": "BTCUSD", "fundingRate": "0.002"},
            ),
            (
                Exchange.DERIBIT,
                "deribit",
                "get_deribit_funding_response",
                "timestamp",
                {"interest_1h": "0.002", "interest_8h": "0.016", "index_price": "100"},
            ),
            (
                Exchange.HYPERLIQUID,
                "hyperliquid",
                "get_hyperliquid_funding_response",
                "time",
                {"coin": "BTC", "fundingRate": "0.002", "premium": "0"},
            ),
        ):
            self.market.settlements = [ms(boundary)]
            self.collect("funding", exchange, boundary, boundary + HOUR)
            before = list(self.rates(exchange).values())
            for value in (False, True):
                with self.subTest(exchange=exchange, value=value):
                    rows = [row | {field: value}]
                    payload = {"list": rows} if module == "bybit" else rows
                    with (
                        patch(
                            "quant_tick.exchanges.api.get_binance_futures_funding_interval",
                            return_value=8 * HOUR,
                        ),
                        patch(
                            f"quant_tick.exchanges.{module}.funding.{helper}",
                            return_value=payload,
                        ),
                        self.assertRaisesRegex(TypeError, "timestamp"),
                    ):
                        self.collect("funding", exchange, boundary, boundary + HOUR)
                    self.assertEqual(list(self.rates(exchange).values()), before)

    def test_boolean_funding_intervals_do_not_poison_later_collection(self):
        boundary = START + 8 * HOUR
        for exchange in (
            Exchange.BINANCE_FUTURES,
            Exchange.BYBIT_LINEAR,
            Exchange.BYBIT_INVERSE,
        ):
            symbol = self.symbols[exchange]
            for value in (False, True):
                with self.subTest(exchange=exchange, value=value):
                    if exchange == Exchange.BINANCE_FUTURES:
                        target = "quant_tick.exchanges.binance_futures.funding.get_binance_funding_response"
                        payload = [
                            {"symbol": symbol.api_symbol, "fundingIntervalHours": value}
                        ]
                    else:
                        target = "quant_tick.exchanges.bybit.funding.get_bybit_result"
                        payload = {
                            "list": [
                                {"symbol": symbol.api_symbol, "fundingInterval": value}
                            ]
                        }
                    with (
                        patch(target, return_value=payload),
                        self.assertRaisesRegex(ValueError, "interval"),
                    ):
                        self.collect("funding", exchange, boundary, boundary + HOUR)
                    symbol.refresh_from_db()
                    self.assertIsNone(symbol.funding_interval)
            self.market.settlements = [ms(boundary)]
            self.collect("funding", exchange, boundary, boundary + HOUR)
            symbol.refresh_from_db()
            self.assertEqual(symbol.funding_interval, 8 * HOUR)
            self.assertEqual(self.rates(exchange).count(), 1)

    def test_malformed_funding_response_preserves_saved_rate(self):
        boundary = START + 8 * HOUR
        for exchange, path, payloads in (
            (
                Exchange.DERIBIT,
                "quant_tick.exchanges.deribit.funding.get_deribit_result",
                ({}, ""),
            ),
            (
                Exchange.PHOENIX,
                "quant_tick.exchanges.phoenix.funding.get_phoenix_response",
                (
                    {"symbol": "BTC", "rates": {}},
                    {"symbol": "BTC", "rates": ""},
                    {
                        "symbol": "BTC",
                        "rates": [
                            {
                                "timestamp": int(boundary.timestamp()),
                                "fundingRatePercentage": False,
                            }
                        ],
                    },
                ),
            ),
        ):
            self.market.settlements = [ms(boundary)]
            self.collect("funding", exchange, boundary, boundary + HOUR)
            before = list(self.rates(exchange).values())
            for payload in payloads:
                with self.subTest(exchange=exchange, payload=payload):
                    with (
                        patch(path, return_value=payload),
                        self.assertRaises((TypeError, ValueError)),
                    ):
                        self.collect("funding", exchange, boundary, boundary + HOUR)
                    self.assertEqual(list(self.rates(exchange).values()), before)

        # A numeric zero remains a valid reported funding rate.
        with patch(
            "quant_tick.exchanges.phoenix.funding.get_phoenix_response",
            return_value={
                "symbol": "BTC",
                "rates": [
                    {"timestamp": int(boundary.timestamp()), "fundingRatePercentage": 0}
                ],
            },
        ):
            self.collect("funding", Exchange.PHOENIX, boundary, boundary + HOUR)
        self.assertEqual(self.rates(Exchange.PHOENIX).get().funding_rate, 0)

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

    def test_funding_retry_and_gap_fill_use_the_same_normalized_window(self):
        boundary = START + 8 * HOUR
        for exchange in PERPETUALS:
            for offset in (-1799, -1, 0, 1, 1799):
                with self.subTest(exchange=exchange, offset=offset):
                    self.market.settlements = [
                        ms(boundary + pd.Timedelta(seconds=offset))
                    ]
                    self.collect("funding", exchange, boundary - HOUR, boundary + HOUR)
                    self.assertEqual(self.rates(exchange).count(), 1)
                    before = self.rates(exchange).get(timestamp=boundary)
                    self.collect("funding", exchange, boundary, boundary + HOUR)
                    after = self.rates(exchange).get(timestamp=boundary)
                    self.assertEqual(after.funding_rate, Decimal("0.002"))
                    self.assertEqual(after.json_data, before.json_data)
                    self.rates(exchange).delete()
                    self.collect(
                        "funding", exchange, boundary, boundary + HOUR, retry=False
                    )
                    self.assertEqual(
                        self.rates(exchange).get(timestamp=boundary).json_data,
                        before.json_data,
                    )

    def test_funding_market_mismatch_preserves_saved_rate(self):
        boundary = START + 8 * HOUR
        for exchange in PERPETUALS - {Exchange.DERIBIT}:
            with self.subTest(exchange=exchange):
                self.market.identity = None
                self.market.settlements = [ms(boundary)]
                self.collect("funding", exchange, boundary, boundary + HOUR)
                before = list(self.rates(exchange).values())
                self.market.identity = "ETH"
                with self.assertRaisesRegex(ValueError, "unexpected market"):
                    self.collect("funding", exchange, boundary, boundary + HOUR)
                self.assertEqual(list(self.rates(exchange).values()), before)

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

    def collect_candle_window(self, v, a, b, retry=False, resolution="1h"):
        self.collect("exchange_candles", v, a, b, retry=retry, resolution=resolution)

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
