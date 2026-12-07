from datetime import UTC, date, datetime, timedelta
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from django.test import TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.exchanges.api import candles_api, funding_api, trades_api

from ..base import BaseSymbolTest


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

    def test_trades_api_dispatches_binance_futures_exchange(self):
        symbol = self.get_symbol(
            exchange=Exchange.BINANCE_FUTURES,
            api_symbol="BTCUSDT",
            symbol_type=SymbolType.PERPETUAL,
        )
        ts_to = self.timestamp_from + timedelta(days=1)

        with patch("quant_tick.exchanges.api.binance_futures_trades") as mocked:
            trades_api(symbol, self.timestamp_from, ts_to, Mock())

        mocked.assert_called_once()
        self.assertEqual(mocked.call_args.args[0], symbol)

    def test_trades_api_rejects_binance_perpetual_symbols(self):
        symbol = self.get_symbol(
            exchange=Exchange.BINANCE,
            api_symbol="BTCUSDT",
            symbol_type=SymbolType.PERPETUAL,
        )
        ts_to = self.timestamp_from + timedelta(days=1)

        with self.assertRaises(ValueError):
            trades_api(symbol, self.timestamp_from, ts_to, Mock())

    def test_trades_api_dispatches_deribit_perpetual(self):
        symbol = self.get_symbol(
            exchange=Exchange.DERIBIT,
            api_symbol="BTC-PERPETUAL",
            symbol_type=SymbolType.PERPETUAL,
        )
        ts_to = self.timestamp_from + timedelta(days=1)

        with patch("quant_tick.exchanges.api.deribit_trades") as mocked:
            trades_api(symbol, self.timestamp_from, ts_to, Mock())

        mocked.assert_called_once()
        self.assertEqual(mocked.call_args.args[0], symbol)

    def test_trades_api_dispatches_hyperliquid(self):
        symbol = self.get_symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        ts_to = self.timestamp_from + timedelta(days=1)

        with patch("quant_tick.exchanges.api.hyperliquid_trades") as mocked:
            trades_api(symbol, self.timestamp_from, ts_to, Mock())

        mocked.assert_called_once()
        self.assertEqual(mocked.call_args.args[0], symbol)

    def test_trades_api_dispatches_deribit_spot(self):
        symbol = self.get_symbol(
            exchange=Exchange.DERIBIT,
            api_symbol="BTC_USDC",
            symbol_type=SymbolType.SPOT,
        )
        ts_to = self.timestamp_from + timedelta(days=1)

        with patch("quant_tick.exchanges.api.deribit_trades") as mocked:
            trades_api(symbol, self.timestamp_from, ts_to, Mock())

        mocked.assert_called_once()
        self.assertEqual(mocked.call_args.args[0], symbol)

    def test_trades_api_dispatches_explicit_bybit_market_namespaces(self):
        cases = [
            (Exchange.BYBIT, "BTCUSDT", SymbolType.SPOT),
            (Exchange.BYBIT_LINEAR, "BTCUSDT", SymbolType.PERPETUAL),
            (Exchange.BYBIT_INVERSE, "BTCUSD", SymbolType.PERPETUAL),
        ]
        ts_to = self.timestamp_from + timedelta(days=1)

        for exchange, api_symbol, symbol_type in cases:
            with self.subTest(exchange=exchange):
                symbol = self.get_symbol(
                    exchange=exchange,
                    api_symbol=api_symbol,
                    symbol_type=symbol_type,
                )
                with patch("quant_tick.exchanges.api.bybit_trades") as mocked:
                    trades_api(symbol, self.timestamp_from, ts_to, Mock())

                mocked.assert_called_once()
                self.assertEqual(mocked.call_args.args[0], symbol)

    def test_api_rejects_mismatched_symbol_types(self):
        cases = [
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
