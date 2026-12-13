from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase

from quant_tick.controllers.rest import TradePaginator
from quant_tick.exchanges.coinbase.constants import BTCUSD
from quant_tick.exchanges.coinbase.controllers import (
    CoinbaseTrades,
    coinbase_trades,
)


class CoinbaseTradesTest(SimpleTestCase):
    def get_trade(self, trade_id: int, timestamp: datetime) -> dict:
        return {
            "uid": str(trade_id),
            "timestamp": timestamp,
            "nanoseconds": 0,
            "price": Decimal(100),
            "volume": Decimal(100),
            "notional": Decimal(1),
            "tickRule": 1,
            "index": trade_id,
        }

    def test_trades_sharing_a_boundary_span_pages_but_belong_to_one_minute(self):
        boundary = pd.Timestamp("2026-04-29T00:00Z")
        minute = pd.Timedelta("1min")
        symbol = SimpleNamespace(api_symbol=BTCUSD)
        controller = CoinbaseTrades(symbol, boundary - minute, boundary + minute, None)

        def trade(uid, timestamp):
            return {
                "trade_id": uid,
                "time": timestamp.isoformat(),
                "price": "100",
                "size": "1",
                "side": "buy",
            }

        first = [trade(4, boundary + minute / 2), trade(3, boundary)]
        second = [trade(2, boundary), trade(1, boundary - minute / 2)]
        with (
            patch.object(controller, "get_pagination_id", return_value=None),
            patch("quant_tick.exchanges.coinbase.trades.TRADE_MAX_RESULTS", 2),
            patch("quant_tick.controllers.rest.time.sleep"),
            patch(
                "quant_tick.exchanges.coinbase.trades.get_coinbase_api_response",
                side_effect=[first, second, []],
            ) as fetch,
        ):
            paginator = TradePaginator(controller)
            newer = paginator.fetch(boundary, boundary + minute)
            older = paginator.fetch(boundary - minute, boundary)
            self.assertEqual(newer.uid.tolist(), ["2", "3", "4"])
            self.assertEqual(older.uid.tolist(), ["1"])

            for start in (boundary, boundary - minute):
                fetch.side_effect = [first, first]
                with (
                    self.subTest(start=start),
                    self.assertRaisesRegex(ValueError, "cursor did not advance"),
                ):
                    controller.fetch_rest_data_frame(start, boundary + minute)

    def test_sequence_gap_reports_sentry_error(self):
        ts_from = datetime(2026, 4, 29, tzinfo=UTC)
        trades = [
            self.get_trade(1, ts_from),
            self.get_trade(3, ts_from + pd.Timedelta("1min")),
        ]
        controller = CoinbaseTrades.__new__(CoinbaseTrades)
        controller.symbol = SimpleNamespace(api_symbol=BTCUSD)

        with (
            patch("quant_tick.exchanges.coinbase.controllers.sentry_sdk") as sentry,
            self.assertLogs(
                "quant_tick.exchanges.coinbase.controllers", level="WARNING"
            ) as logs,
        ):
            controller.assert_data_frame(
                ts_from,
                ts_from + pd.Timedelta("2min"),
                pd.DataFrame(trades),
                trades,
            )

        self.assertIn("Coinbase trade sequence gap", logs.output[0])
        sentry.capture_message.assert_called_once()
        message = sentry.capture_message.call_args.args[0]
        self.assertIn(message, logs.output[0])
        self.assertEqual(sentry.capture_message.call_args.kwargs, {"level": "error"})

    def test_coinbase_trades_uses_exchange_controller(self):
        ts_from = datetime(2026, 5, 4, tzinfo=UTC)
        ts_to = datetime(2026, 5, 5, tzinfo=UTC)
        symbol = SimpleNamespace()

        with patch("quant_tick.exchanges.coinbase.controllers.CoinbaseTrades") as spot:
            coinbase_trades(symbol, ts_from, ts_to, on_data_frame=lambda *args: None)

        spot.assert_called_once()
        spot.return_value.main.assert_called_once()
