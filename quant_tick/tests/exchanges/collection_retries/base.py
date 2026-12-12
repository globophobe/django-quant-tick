from contextlib import ExitStack
from io import StringIO
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import httpx2
import pandas as pd
from django.core.management import call_command
from django.test import TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.exchanges.hyperliquid.constants import INTERVAL_MILLIS
from quant_tick.models import ExchangeCandleData, FundingData
from quant_tick.tests.base import BaseSymbolTest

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


class CollectionRetryTestCase(BaseSymbolTest, TestCase):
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

    def collect_candle_window(self, v, a, b, retry=False, resolution="1h"):
        self.collect("exchange_candles", v, a, b, retry=retry, resolution=resolution)
