from decimal import Decimal
from unittest.mock import patch

import pandas as pd

from quant_tick.constants import Exchange

from .base import HOUR, PERPETUALS, START, CollectionRetryTestCase, ms


class FundingRetryTest(CollectionRetryTestCase):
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

    def test_out_of_range_funding_pages_preserve_saved_rates(self):
        boundary = START + 8 * HOUR
        self.market.settlements = [ms(boundary)]
        for exchange in PERPETUALS - {Exchange.PHOENIX}:
            self.collect("funding", exchange, boundary, boundary + HOUR)
            before = list(self.rates(exchange).values())
            self.assertEqual(len(before), 1)
            for page in (
                [ms(boundary - 24 * HOUR)],
                [ms(boundary), ms(boundary + 24 * HOUR)],
            ):
                with self.subTest(exchange=exchange, page=page):
                    with (
                        patch.object(self.market, "fund_times", return_value=page),
                        self.assertRaisesRegex(ValueError, "outside"),
                    ):
                        self.collect("funding", exchange, boundary, boundary + HOUR)
                    self.assertEqual(list(self.rates(exchange).values()), before)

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
