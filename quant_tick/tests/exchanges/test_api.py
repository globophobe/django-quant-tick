from datetime import UTC, date, datetime, timedelta
from itertools import product
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from django.test import SimpleTestCase, TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.exchanges.api import (
    candles_api,
    exchange_candles_api,
    funding_api,
    trades_api,
)
from quant_tick.models import Symbol

from ..base import BaseSymbolTest


class ExchangeDispatchTest(SimpleTestCase):
    start = datetime(2026, 4, 25, tzinfo=UTC)
    end = start + timedelta(days=1)

    def test_trade_adapters_receive_the_correct_market(self):
        for exchange, name, kind, adapter in (
            (
                Exchange.BINANCE_FUTURES,
                "BTCUSDT",
                SymbolType.PERPETUAL,
                "binance_futures_trades",
            ),
            (Exchange.DERIBIT, "BTC-PERPETUAL", SymbolType.PERPETUAL, "deribit_trades"),
            (Exchange.DERIBIT, "BTC_USDC", SymbolType.SPOT, "deribit_trades"),
            (Exchange.HYPERLIQUID, "BTC", SymbolType.PERPETUAL, "hyperliquid_trades"),
            (Exchange.BYBIT, "BTCUSDT", SymbolType.SPOT, "bybit_trades"),
            (Exchange.BYBIT_LINEAR, "BTCUSDT", SymbolType.PERPETUAL, "bybit_trades"),
            (Exchange.BYBIT_INVERSE, "BTCUSD", SymbolType.PERPETUAL, "bybit_trades"),
        ):
            with (
                self.subTest(exchange=exchange, symbol=name),
                patch(f"quant_tick.exchanges.api.{adapter}") as fetch,
            ):
                symbol = Symbol(exchange=exchange, api_symbol=name, symbol_type=kind)
                on_frame = Mock()
                trades_api(symbol, self.start, self.end, on_frame)
                fetch.assert_called_once_with(
                    symbol,
                    timestamp_from=self.start,
                    timestamp_to=self.end,
                    on_data_frame=on_frame,
                    retry=False,
                    verbose=False,
                )

    def test_candles_api_forwards_resolution_only_when_requested(self):
        markets = (
            (Exchange.BINANCE, "BTCUSDT", SymbolType.SPOT, "binance_candles"),
            (
                Exchange.BINANCE_FUTURES,
                "BTCUSDT",
                SymbolType.PERPETUAL,
                "binance_futures_candles",
            ),
            (Exchange.BITFINEX, "tBTCUSD", SymbolType.SPOT, "bitfinex_candles"),
            (Exchange.COINBASE, "BTC-USD", SymbolType.SPOT, "coinbase_candles"),
        )
        for market, options in product(markets, ({}, {"resolution": "2h"})):
            exchange, name, kind, adapter = market
            with (
                self.subTest(exchange=exchange, **options),
                patch(f"quant_tick.exchanges.api.{adapter}") as fetch,
            ):
                symbol = Symbol(exchange=exchange, api_symbol=name, symbol_type=kind)
                result = candles_api(symbol, self.start, self.end, **options)
                fetch.assert_called_once_with(
                    name,
                    timestamp_from=self.start,
                    timestamp_to=self.end,
                    **options,
                )
                self.assertIs(result, fetch.return_value)

    def test_exchange_candles_use_symbol_resolution_unless_overridden(self):
        for exchange, name, adapter, configured, requested in (
            (Exchange.BITFINEX, "tBTCF0:USTF0", "bitfinex_candles", "1h", None),
            (Exchange.DERIBIT, "BTC-PERPETUAL", "deribit_candles", "8h", None),
            (Exchange.HYPERLIQUID, "BTC", "hyperliquid_candles", "4h", None),
            (Exchange.HYPERLIQUID, "BTC", "hyperliquid_candles", "", "4h"),
            (Exchange.HYPERLIQUID, "BTC", "hyperliquid_candles", "1h", "4h"),
        ):
            with (
                self.subTest(
                    exchange=exchange, configured=configured, requested=requested
                ),
                patch(f"quant_tick.exchanges.api.{adapter}") as fetch,
            ):
                symbol = Symbol(
                    exchange=exchange,
                    api_symbol=name,
                    symbol_type=SymbolType.PERPETUAL,
                    exchange_candle_resolution=configured,
                )
                result = exchange_candles_api(
                    symbol, self.start, self.end, resolution=requested
                )
                fetch.assert_called_once_with(
                    name,
                    timestamp_from=self.start,
                    timestamp_to=self.end,
                    resolution=requested or configured,
                )
                self.assertIs(result, fetch.return_value)

    def test_exchange_candles_require_a_resolution(self):
        symbol = Symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        with self.assertRaisesRegex(ValueError, "resolution is required"):
            exchange_candles_api(symbol, self.start, self.end)

    def test_funding_adapters_receive_the_perpetual_market_and_interval(self):
        for exchange, name, adapter, options in (
            (Exchange.HYPERLIQUID, "BTC", "hyperliquid_funding", {}),
            (Exchange.BITFINEX, "tBTCF0:USTF0", "bitfinex_funding", {}),
            (Exchange.DERIBIT, "BTC-PERPETUAL", "deribit_funding", {}),
            (
                Exchange.BINANCE_FUTURES,
                "BTCUSDT",
                "binance_futures_funding",
                {"funding_interval": None},
            ),
            (
                Exchange.BYBIT_LINEAR,
                "BTCUSDT",
                "bybit_funding",
                {"category": "linear", "funding_interval": None},
            ),
            (
                Exchange.BYBIT_INVERSE,
                "BTCUSD",
                "bybit_funding",
                {"category": "inverse", "funding_interval": None},
            ),
        ):
            with (
                self.subTest(exchange=exchange),
                patch("quant_tick.exchanges.api.refresh_funding_interval") as refresh,
                patch(f"quant_tick.exchanges.api.{adapter}") as fetch,
            ):
                symbol = Symbol(
                    exchange=exchange, api_symbol=name, symbol_type=SymbolType.PERPETUAL
                )
                result = funding_api(symbol, self.start, self.end)
                refresh.assert_called_once_with(symbol)
                fetch.assert_called_once_with(name, self.start, self.end, **options)
                self.assertIs(result, fetch.return_value)

    def test_funding_rejects_spot_symbols(self):
        symbol = Symbol(
            exchange=Exchange.BINANCE, api_symbol="BTCUSDT", symbol_type=SymbolType.SPOT
        )
        with self.assertRaisesRegex(ValueError, "perpetual"):
            funding_api(symbol, self.start, self.end)


class CandlesApiTest(BaseSymbolTest, TestCase):
    def test_public_dispatcher_keeps_the_repeated_dst_hour(self):
        zone = ZoneInfo("America/New_York")
        start = datetime(2026, 11, 1, 1, tzinfo=zone, fold=0)
        end = datetime(2026, 11, 1, 1, tzinfo=zone, fold=1)
        opening, closing = start.astimezone(UTC), end.astimezone(UTC)
        for exchange in (Exchange.BYBIT_LINEAR, Exchange.HYPERLIQUID):
            for utc in (False, True):
                with self.subTest(exchange=exchange, utc=utc):
                    symbol = self.get_symbol(
                        exchange=exchange,
                        api_symbol="BTC"
                        if exchange == Exchange.HYPERLIQUID
                        else "BTCUSDT",
                        symbol_type=SymbolType.PERPETUAL,
                    )
                    if exchange == Exchange.BYBIT_LINEAR:
                        target = "quant_tick.exchanges.bybit.candles.get_bybit_candle_response"
                        response = {
                            "list": [
                                [
                                    str(int(opening.timestamp() * 1000)),
                                    "100",
                                    "100",
                                    "100",
                                    "100",
                                    "1",
                                    "100",
                                ]
                            ]
                        }
                    else:
                        target = "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response"
                        response = [
                            {
                                "t": int(at.timestamp() * 1000),
                                "s": "BTC",
                                "i": "1h",
                                "o": "100",
                                "h": "100",
                                "l": "100",
                                "c": "100",
                                "v": "1",
                                "n": 1,
                            }
                            for at in (opening, closing)
                        ]
                    with (
                        patch(target, return_value=response) as fetch,
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.available",
                            return_value=False,
                        ),
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                            return_value=closing + timedelta(hours=1),
                        ),
                    ):
                        frame = candles_api(
                            symbol,
                            opening if utc else start,
                            closing if utc else end,
                            resolution=60,
                        )
                    fetch.assert_called_once()
                    self.assertEqual(list(frame.index), [opening])
                    symbol.delete()


class TradesApiTest(BaseSymbolTest, TestCase):
    def test_trades_api_clamps_timestamp_from_to_symbol_date_from(self):
        symbol = self.get_symbol()
        symbol.date_from = date(2013, 1, 20)
        symbol.save()
        on_data_frame = Mock()

        with patch("quant_tick.exchanges.api.coinbase_trades") as mock_trades:
            trades_api(
                symbol,
                datetime(2013, 1, 1, tzinfo=UTC),
                datetime(2013, 1, 21, tzinfo=UTC),
                on_data_frame,
            )

        mock_trades.assert_called_once()
        self.assertEqual(mock_trades.call_args.args[0], symbol)
        self.assertEqual(
            mock_trades.call_args.kwargs["timestamp_from"],
            datetime(2013, 1, 20, tzinfo=UTC),
        )
        self.assertEqual(
            mock_trades.call_args.kwargs["timestamp_to"],
            datetime(2013, 1, 21, tzinfo=UTC),
        )

    def test_trades_api_skips_before_symbol_date_from(self):
        symbol = self.get_symbol()
        symbol.date_from = date(2013, 1, 20)
        symbol.save()

        with patch("quant_tick.exchanges.api.coinbase_trades") as mock_trades:
            trades_api(
                symbol,
                datetime(2013, 1, 1, tzinfo=UTC),
                datetime(2013, 1, 19, tzinfo=UTC),
                Mock(),
            )

        mock_trades.assert_not_called()

    def test_api_rejects_mismatched_symbol_types(self):
        cases = [
            (Exchange.BINANCE, SymbolType.PERPETUAL),
            (Exchange.BYBIT, SymbolType.PERPETUAL),
            (Exchange.BYBIT_LINEAR, SymbolType.SPOT),
            (Exchange.BYBIT_INVERSE, SymbolType.SPOT),
            (Exchange.PHOENIX, SymbolType.SPOT),
        ]
        ts_to = self.timestamp_from + timedelta(days=1)

        for exchange, symbol_type in cases:
            with self.subTest(exchange=exchange):
                symbol = self.get_symbol(
                    exchange=exchange,
                    api_symbol=f"BTC-{exchange}",
                    symbol_type=symbol_type,
                )
                with self.assertRaises(ValueError):
                    trades_api(symbol, self.timestamp_from, ts_to, Mock())
                with self.assertRaises(ValueError):
                    candles_api(symbol, self.timestamp_from, ts_to, resolution="1m")

    def test_bitmex_collectors_are_retired_but_symbol_identity_remains_valid(self):
        symbol = self.get_symbol(
            exchange=Exchange.BITMEX,
            api_symbol="XBTUSD",
            symbol_type=SymbolType.PERPETUAL,
        )
        ts_to = self.timestamp_from + timedelta(days=1)

        with self.assertRaisesRegex(NotImplementedError, "Trade collection"):
            trades_api(symbol, self.timestamp_from, ts_to, Mock())
        with self.assertRaisesRegex(NotImplementedError, "candle collection"):
            candles_api(symbol, self.timestamp_from, ts_to)
        with self.assertRaisesRegex(NotImplementedError, "Funding is not implemented"):
            funding_api(symbol, self.timestamp_from, ts_to)
