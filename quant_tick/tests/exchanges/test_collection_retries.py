from contextlib import ExitStack
from decimal import Decimal
from io import StringIO
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import httpx2
import pandas as pd
from django.core.management import call_command
from django.test import TestCase

from quant_tick.constants import Exchange, SymbolType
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
                    ],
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
                        "T": ts + 59999,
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
                with self.subTest(exchange=exchange, retry=retry):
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
        for exchange, path, row in (
            (
                Exchange.COINBASE,
                "quant_tick.exchanges.coinbase.candles.get_coinbase_api_response",
                [False, 90, 110, 100, 101, 1],
            ),
            (
                Exchange.PHOENIX,
                "quant_tick.exchanges.phoenix.candles.get_phoenix_response",
                {"time": False},
            ),
        ):
            with self.subTest(exchange=exchange):
                self.market.set_candles(START, 6)
                self.collect("exchange_candles", exchange, START, START + 6 * MINUTE)
                before = list(self.candles(exchange).values())
                with (
                    patch(path, return_value=[row]),
                    self.assertRaisesRegex(TypeError, "timestamp"),
                ):
                    self.collect(
                        "exchange_candles", exchange, START, START + 6 * MINUTE
                    )
                self.assertEqual(list(self.candles(exchange).values()), before)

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
        self.assertEqual(self.market.calls, [])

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
