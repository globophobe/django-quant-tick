from datetime import UTC, datetime
from decimal import Decimal
from itertools import product

from django.test import TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.models import Symbol, WebSocketData


class WebSocketDataTest(TestCase):
    def get_trade(self, uid: str = "ws-1") -> dict:
        return {
            "uid": uid,
            "timestamp": "2026-05-10T10:00:10Z",
            "nanoseconds": 0,
            "price": "100",
            "volume": "1000",
            "notional": "10",
            "tickRule": 1,
            "ticks": 1,
            "high": "100",
            "low": "100",
            "totalBuyVolume": "1000",
            "totalVolume": "1000",
            "totalBuyNotional": "10",
            "totalNotional": "10",
            "totalBuyTicks": 1,
            "totalTicks": 1,
        }

    def test_for_symbol_filters_significant_trade_filter(self):
        symbol = Symbol.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            significant_trade_filter=1000,
        )
        timestamp = datetime(2026, 5, 10, 10, tzinfo=UTC)
        expected = WebSocketData.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            significant_trade_filter=1000,
            timestamp=timestamp,
            filtered_trades=[self.get_trade()],
        )
        WebSocketData.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            significant_trade_filter=500,
            timestamp=timestamp,
            filtered_trades=[self.get_trade()],
        )

        rows = list(WebSocketData.objects.for_symbol(symbol))

        self.assertEqual(rows, [expected])

    def test_for_symbol_isolates_bybit_market_namespaces(self):
        spot = Symbol.objects.create(
            exchange=Exchange.BYBIT,
            api_symbol="BTCUSDT",
            symbol_type=SymbolType.SPOT,
            significant_trade_filter=1000,
        )
        linear = Symbol.objects.create(
            exchange=Exchange.BYBIT_LINEAR,
            api_symbol="BTCUSDT",
            symbol_type=SymbolType.PERPETUAL,
            significant_trade_filter=1000,
        )
        timestamp = datetime(2026, 5, 10, 10, tzinfo=UTC)
        spot_row = WebSocketData.objects.create(
            exchange=Exchange.BYBIT,
            api_symbol="BTCUSDT",
            significant_trade_filter=1000,
            timestamp=timestamp,
            filtered_trades=[self.get_trade("spot")],
        )
        linear_row = WebSocketData.objects.create(
            exchange=Exchange.BYBIT_LINEAR,
            api_symbol="BTCUSDT",
            significant_trade_filter=1000,
            timestamp=timestamp,
            filtered_trades=[self.get_trade("linear")],
        )

        self.assertEqual(list(WebSocketData.objects.for_symbol(spot)), [spot_row])
        self.assertEqual(
            list(WebSocketData.objects.for_symbol(linear)),
            [linear_row],
        )

    def test_get_data_frames_parses_only_enabled_trade_payloads(self):
        symbol = Symbol.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            significant_trade_filter=1000,
        )
        data = WebSocketData.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            significant_trade_filter=1000,
            timestamp=datetime(2026, 5, 10, 10, tzinfo=UTC),
            raw_trades=[self.get_trade("6291886372")],
            aggregated_trades=[
                {
                    **self.get_trade("6291886372"),
                    "ticks": 2,
                    "additionalUids": ["6291886373"],
                }
            ],
            filtered_trades=[self.get_trade("6291886372")],
        )
        fields = ("raw_trades", "aggregated_trades", "filtered_trades")
        for enabled in product((False, True), repeat=3):
            with self.subTest(enabled=enabled):
                symbol.save_raw, symbol.save_aggregated = enabled[:2]
                symbol.significant_trade_filter = 1000 if enabled[2] else 0
                selected = [field for field, used in zip(fields, enabled) if used]
                row = WebSocketData.objects.only("timestamp", *selected).get(pk=data.pk)
                with self.assertNumQueries(0):
                    frames = row.get_data_frames(symbol)
                for frame, used in zip(frames, enabled):
                    if not used:
                        self.assertIsNone(frame)
                        continue
                    self.assertEqual(frame.iloc[0].uid, "6291886372")
                    self.assertNotIn("additionalUids", frame)
                    self.assertEqual(
                        frame.iloc[0].timestamp.to_pydatetime(),
                        datetime(2026, 5, 10, 10, 0, 10, tzinfo=UTC),
                    )
                    self.assertEqual(frame.iloc[0].totalVolume, Decimal(1000))

    def test_get_data_frames_preserves_equal_timestamp_order(self):
        symbol = Symbol.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            significant_trade_filter=1000,
        )
        data = WebSocketData(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            significant_trade_filter=1000,
            timestamp=datetime(2026, 5, 10, 10, tzinfo=UTC),
            filtered_trades=[self.get_trade("z"), self.get_trade("a")],
        )

        _raw_trades, _aggregated_trades, filtered_trades = data.get_data_frames(symbol)

        self.assertEqual(list(filtered_trades.uid), ["z", "a"])
