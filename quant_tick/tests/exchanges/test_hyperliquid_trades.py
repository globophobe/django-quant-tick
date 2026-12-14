import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import Mock, patch

import httpx2
import pandas as pd
import time_machine
from django.test import SimpleTestCase, TestCase

from quant_tick.constants import RETRY_INDETERMINATE, Exchange, FileData, SymbolType
from quant_tick.exchanges.api import api
from quant_tick.exchanges.hyperliquid.candles import native_hyperliquid_candles
from quant_tick.exchanges.hyperliquid.controllers import (
    HyperliquidTradesWebSocket,
    hyperliquid_trades,
)
from quant_tick.models import TradeData, WebSocketData

from ..base import BaseWriteTradeDataTest


class HyperliquidTradesTest(SimpleTestCase):
    def test_spot_and_perpetual_controller_selection_follows_provider_availability(
        self,
    ):
        start = datetime(2026, 7, 31, 1, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        on_data_frame = Mock()
        for coin, kind in (("BTC", SymbolType.PERPETUAL), ("@142", SymbolType.SPOT)):
            symbol = Mock(api_symbol=coin, symbol_type=kind)
            for key in ("", "test-key"):
                with (
                    self.subTest(coin=coin, key=bool(key)),
                    patch.dict(os.environ, {"QUICKNODE_API_KEY": key}),
                    patch(
                        "quant_tick.exchanges.hyperliquid.controllers.HyperliquidTradesWebSocket"
                    ) as native,
                    patch(
                        "quant_tick.exchanges.hyperliquid.controllers.HyperliquidTrades"
                    ) as hybrid,
                ):
                    hyperliquid_trades(symbol, start, end, on_data_frame)
                    selected, unused = (hybrid, native) if key else (native, hybrid)
                    selected.assert_called_once_with(
                        symbol,
                        timestamp_from=start,
                        timestamp_to=end,
                        on_data_frame=on_data_frame,
                        retry=False,
                        verbose=False,
                    )
                    selected.return_value.main.assert_called_once_with()
                    unused.assert_not_called()

    def test_websocket_controller_uses_one_minute_candles(self):
        symbol = Mock(api_symbol="BTC")
        timestamp_from = datetime(2026, 7, 31, 1, tzinfo=UTC)
        timestamp_to = timestamp_from + timedelta(minutes=1)
        expected = pd.DataFrame([])
        controller = HyperliquidTradesWebSocket(
            symbol,
            timestamp_from,
            timestamp_to,
            Mock(),
        )

        with patch(
            "quant_tick.exchanges.hyperliquid.controllers.hyperliquid_candles",
            return_value=expected,
        ) as candles:
            result = controller.get_candles(timestamp_from, timestamp_to)

        candles.assert_called_once_with(
            "BTC",
            timestamp_from,
            timestamp_to,
            resolution="1m",
            allow_quicknode=False,
        )
        self.assertIs(result, expected)


@patch.dict(os.environ, {"QUICKNODE_API_KEY": ""})
class HyperliquidWebSocketValidationTest(BaseWriteTradeDataTest, TestCase):
    def setUp(self):
        super().setUp()
        self.timestamp_from = datetime(2026, 7, 31, 1, tzinfo=UTC)

    @staticmethod
    def get_filtered_trade(uid: str, timestamp: datetime, notional: str) -> dict:
        price = Decimal(64000)
        base_quantity = Decimal(notional)
        quote_quantity = price * base_quantity
        return {
            "uid": uid,
            "timestamp": timestamp.isoformat(),
            "nanoseconds": 0,
            "price": str(price),
            "volume": str(quote_quantity),
            "notional": str(base_quantity),
            "tickRule": 1,
            "ticks": 1,
            "high": str(price),
            "low": str(price),
            "totalBuyVolume": str(quote_quantity),
            "totalVolume": str(quote_quantity),
            "totalBuyNotional": str(base_quantity),
            "totalNotional": str(base_quantity),
            "totalBuyTicks": 1,
            "totalTicks": 1,
        }

    def create_websocket_minute(
        self,
        timestamp: datetime,
        uid: str,
        notional: str,
    ) -> None:
        WebSocketData.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            significant_trade_filter=1000,
            timestamp=timestamp,
            filtered_trades=[self.get_filtered_trade(uid, timestamp, notional)],
        )

    def test_websocket_minutes_retain_validation_state(self):
        second_minute = self.timestamp_from + timedelta(minutes=1)
        third_minute = self.timestamp_from + timedelta(minutes=2)
        timestamp_to = self.timestamp_from + timedelta(minutes=3)
        symbol = self.get_symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=False,
            significant_trade_filter=1000,
        )
        self.create_websocket_minute(self.timestamp_from, "valid", "1.5")
        self.create_websocket_minute(second_minute, "invalid", "2")
        self.create_websocket_minute(third_minute, "indeterminate", "3")
        candles = pd.DataFrame(
            {"notional": [Decimal("1.5"), Decimal("1.5")]},
            index=[self.timestamp_from, second_minute],
        )

        with (
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.hyperliquid_candles",
                return_value=candles,
            ),
            patch(
                "quant_tick.controllers.rest.ExchangeWebSocket."
                "get_websocket_timestamp_from",
                return_value=self.timestamp_from,
            ),
        ):
            api(symbol, self.timestamp_from, timestamp_to)

        rows = list(TradeData.objects.filter(symbol=symbol).order_by("timestamp"))
        self.assertEqual([row.ok for row in rows], [True, False, None])
        self.assertEqual(
            [row.uid for row in rows],
            ["valid", "invalid", "indeterminate"],
        )
        for row in rows:
            self.assertTrue(row.has_data_frame(FileData.FILTERED))


@patch.dict(os.environ, {"QUICKNODE_API_KEY": "test-key"})
class HyperliquidBackfillTest(BaseWriteTradeDataTest, TestCase):
    def setUp(self):
        super().setUp()
        self.start = datetime(2026, 7, 31, 1, tzinfo=UTC)
        self.end = self.start + timedelta(minutes=3)
        self.symbol = self.get_symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_aggregated=True,
            significant_trade_filter=1,
        )
        self.candles = pd.DataFrame(
            {"notional": [Decimal(1)] * 3},
            index=pd.date_range(self.start, periods=3, freq="min"),
        )
        for target, value in (
            (
                "quant_tick.exchanges.hyperliquid.controllers.native_hyperliquid_candles",
                self.candles,
            ),
            (
                "quant_tick.exchanges.hyperliquid.controllers.history_start",
                pd.Timestamp(self.start) - pd.Timedelta(days=1),
            ),
        ):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def websocket_minute(self, minute, quantity="1"):
        timestamp = self.start + timedelta(minutes=minute)
        WebSocketData.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol=self.symbol.api_symbol,
            significant_trade_filter=1,
            timestamp=timestamp,
            raw_trades=[
                {
                    "uid": "native-" + str(minute),
                    "timestamp": timestamp.isoformat(),
                    "nanoseconds": 0,
                    "price": "100",
                    "notional": quantity,
                    "volume": str(Decimal(quantity) * 100),
                    "tickRule": 1,
                }
            ],
        )

    def vendor_minute(self, minute):
        return {
            "block_number": minute + 100,
            "trade_id": 123456789 + minute,
            "timestamp": pd.Timestamp(
                self.start + timedelta(minutes=minute, seconds=1)
            ),
            "price": Decimal(100),
            "size": Decimal(1),
            "side": "B",
        }

    def test_unfinished_native_candle_leaves_the_minute_for_quicknode(self):
        end = self.start + timedelta(minutes=1)
        opening = int(end.timestamp() * 1000)
        bar = {
            "t": opening,
            "T": opening + 59_999,
            "o": "100",
            "h": "100",
            "l": "100",
            "c": "100",
            "v": "1",
            "n": 1,
        }
        with (
            time_machine.travel(end, tick=False),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                return_value=[bar],
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.native_hyperliquid_candles",
                side_effect=native_hyperliquid_candles,
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.history_start",
                return_value=pd.Timestamp(self.start),
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.validation_candles",
                return_value=self.candles.iloc[:1],
            ),
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades",
                return_value=[self.vendor_minute(0)],
            ) as fetch,
        ):
            api(self.symbol, self.start, end, retry=RETRY_INDETERMINATE)
        fetch.assert_called_once_with("BTC", self.start, end)
        self.assertTrue(TradeData.objects.get(symbol=self.symbol).ok)

    def test_missing_or_invalid_native_minute_uses_only_vendor_remainder(self):
        symbols = (
            self.symbol,
            self.get_symbol(
                exchange=Exchange.HYPERLIQUID,
                api_symbol="@142",
                symbol_type=SymbolType.SPOT,
                save_aggregated=True,
                significant_trade_filter=1,
            ),
        )
        for symbol in symbols:
            self.symbol = symbol
            with self.subTest(coin=symbol.api_symbol):
                self.websocket_minute(1, "0.5")
                self.websocket_minute(2)

                def arriving_websocket(*args, **kwargs):
                    self.websocket_minute(0)
                    return self.candles

                with (
                    time_machine.travel(self.end, tick=False),
                    patch(
                        "quant_tick.exchanges.hyperliquid.controllers.native_hyperliquid_candles",
                        side_effect=arriving_websocket,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.controllers.hyperliquid_candles",
                        side_effect=arriving_websocket,
                    ),
                    patch(
                        "quant_tick.exchanges.quicknode.trades.iter_trades",
                        return_value=[self.vendor_minute(1)],
                    ) as request,
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.quicknode_candles"
                    ) as vendor_candles,
                ):
                    api(self.symbol, self.start, self.end)
                    request.assert_called_once()
                    request.assert_called_once_with(
                        self.symbol.api_symbol,
                        self.start + timedelta(minutes=1),
                        self.start + timedelta(minutes=2),
                    )
                    vendor_candles.assert_not_called()
                    request.reset_mock()
                    api(self.symbol, self.start, self.end)
                    request.assert_not_called()
                    with (
                        patch.dict(os.environ, {"QUICKNODE_API_KEY": ""}),
                        patch(
                            "quant_tick.exchanges.hyperliquid.controllers.hyperliquid_candles",
                            return_value=self.candles,
                        ),
                    ):
                        api(self.symbol, self.start, self.end)
                    request.assert_not_called()
                rows = list(
                    TradeData.objects.filter(symbol=self.symbol).order_by("timestamp")
                )
                self.assertEqual([row.ok for row in rows], [True] * 3)
                self.assertEqual(
                    [row.uid for row in rows],
                    ["native-0", "101:123456790", "native-2"],
                )
                for row in rows:
                    self.assertEqual(set(row.json_data), {"candle"})
                    for field in (FileData.RAW, FileData.AGGREGATED, FileData.FILTERED):
                        frame = row.get_data_frame(field)
                        self.assertEqual(len(frame), 1)
                        self.assertEqual(frame.notional.sum(), Decimal(1))
                        self.assertNotIn("data_source", frame.columns)

    def test_retry_prefers_recovered_native_minute_without_paid_request(self):
        self.websocket_minute(0)
        TradeData.objects.create(
            symbol=self.symbol, timestamp=self.start, frequency=1, ok=False
        )
        with (
            time_machine.travel(self.start + timedelta(minutes=59), tick=False),
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades",
                return_value=[],
            ) as request,
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.history_start",
                return_value=pd.Timestamp(self.start),
            ) as metadata,
        ):
            api(self.symbol, self.start, self.start + timedelta(minutes=1), retry=True)
        request.assert_not_called()
        metadata.assert_not_called()
        stored = TradeData.objects.get(symbol=self.symbol)
        self.assertTrue(stored.ok)
        self.assertEqual(stored.uid, "native-0")

    def test_hourly_retry_uses_validation_totals_and_only_fetches_missing_fills(self):
        end = self.start + timedelta(hours=1)
        TradeData.write(
            self.symbol,
            self.start,
            end,
            self.candles,
            raw_trades=self.get_raw(
                self.start, price=Decimal(100), notional=Decimal(1)
            ),
        )
        self.websocket_minute(1)
        missing = self.start + timedelta(minutes=2)
        with (
            patch(
                "quant_tick.exchanges.api.candles_api",
                side_effect=AssertionError("full OHLC download"),
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.native_hyperliquid_candles",
                return_value=self.candles.iloc[:2],
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.history_start",
                return_value=pd.Timestamp(self.start),
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.validation_candles",
                return_value=self.candles.iloc[2:],
            ) as totals,
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades",
                return_value=[self.vendor_minute(2)],
            ) as fetch,
        ):
            api(self.symbol, self.start, end, retry=True)
            totals.assert_called_once_with("BTC", missing, end)
            fetch.assert_called_once_with("BTC", missing, self.end)
            saved = TradeData.objects.get(symbol=self.symbol)
            self.assertTrue(saved.ok)
            self.assertEqual(saved.frequency, 60)
            for field in FileData:
                self.assertEqual(len(saved.get_data_frame(field)), 3)
            TradeData.objects.filter(pk=saved.pk).update(ok=False)
            api(self.symbol, self.start, end, retry=True)
            self.assertEqual(totals.call_count, 2)
            fetch.assert_called_once()
            saved.refresh_from_db()
            self.assertTrue(saved.ok)

    def test_hourly_retry_needs_full_coverage_before_certifying_saved_trades(self):
        start = pd.Timestamp(self.start)
        end = start + pd.Timedelta("1h")
        middle = start + pd.Timedelta("30min")
        reference = pd.DataFrame(
            {"notional": Decimal(1), "trades": 1}, index=[start, middle]
        )
        original = TradeData.write(
            self.symbol,
            start,
            end,
            reference,
            raw_trades=self.get_raw(middle, price=Decimal(100), notional=Decimal(1)),
        )[0]
        self.assertIs(original.ok, False)
        native = reference.iloc[1:].copy()
        native.attrs["native_coverage_start"] = middle
        with (
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.native_hyperliquid_candles",
                return_value=native,
            ),
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades",
                return_value=[self.vendor_minute(0)],
            ) as fetch,
        ):
            with patch.dict(os.environ, {"QUICKNODE_API_KEY": ""}):
                for lower, upper in (
                    (middle, end),
                    (start, end - timedelta(minutes=1)),
                ):
                    native.attrs.update(coverage_start=lower, coverage_end=upper)
                    api(self.symbol, start, end, retry=True)
                    original.refresh_from_db()
                    self.assertIs(original.ok, False)
                fetch.assert_not_called()

            native.attrs.update(coverage_start=middle, coverage_end=end)
            with (
                patch(
                    "quant_tick.exchanges.hyperliquid.candles.history_start",
                    return_value=start,
                ),
                patch(
                    "quant_tick.exchanges.hyperliquid.controllers.validation_candles",
                    return_value=reference.iloc[:1],
                ),
            ):
                api(self.symbol, start, end, retry=True)
            fetch.assert_called_once_with("BTC", start, start + timedelta(minutes=1))
        repaired = TradeData.objects.get(symbol=self.symbol)
        self.assertTrue(repaired.ok)
        self.assertEqual(repaired.json_data["candle"]["ticks"], 2)

    def test_hourly_retry_requires_all_enabled_websocket_representations(self):
        end = self.start + timedelta(hours=1)
        TradeData.write(
            self.symbol,
            self.start,
            end,
            self.candles,
            raw_trades=self.get_raw(
                self.start, price=Decimal(100), notional=Decimal(1)
            ),
        )
        self.websocket_minute(1)
        self.websocket_minute(2)
        row = WebSocketData.objects.get(timestamp=self.start + timedelta(minutes=2))
        row.aggregated_trades = [row.raw_trades[0] | {"ticks": 1}]
        row.raw_trades = []
        row.save()
        with (
            patch(
                "quant_tick.exchanges.hyperliquid.candles.history_start",
                return_value=None,
            ),
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades",
                return_value=[self.vendor_minute(2)],
            ) as fetch,
        ):
            api(self.symbol, self.start, end, retry=True)
            api(self.symbol, self.start, end, retry=True)
        fetch.assert_called_once_with("BTC", row.timestamp, self.end)
        saved = TradeData.objects.get(symbol=self.symbol)
        self.assertTrue(saved.ok)
        for field in FileData:
            self.assertEqual(len(saved.get_data_frame(field)), 3)

    def test_mismatched_websocket_tick_counts_use_vendor_on_collection_and_retry(self):
        minute = self.start + timedelta(minutes=2)
        self.candles.loc[minute, "notional"] = Decimal(2)
        self.websocket_minute(2, "2")
        row = WebSocketData.objects.get(timestamp=minute)
        row.aggregated_trades = [row.raw_trades[0] | {"ticks": 2}]
        row.save()
        first = self.vendor_minute(2)
        second = first | {"trade_id": first["trade_id"] + 1}
        for retry in (False, True):
            with self.subTest(retry=retry):
                self.candles["trades"] = [1, 1, 2 if retry else None]
                symbol = self.get_symbol(
                    exchange=Exchange.HYPERLIQUID,
                    api_symbol=self.symbol.api_symbol,
                    symbol_type=SymbolType.PERPETUAL,
                    save_aggregated=True,
                    significant_trade_filter=1,
                )
                start, end = minute, self.end
                if retry:
                    start, end = self.start, self.start + timedelta(hours=1)
                    TradeData.write(
                        symbol,
                        start,
                        end,
                        self.candles,
                        raw_trades=self.get_raw(
                            start, price=Decimal(100), notional=Decimal(1)
                        ),
                    )
                    self.websocket_minute(1)
                with (
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.history_start",
                        return_value=None,
                    ),
                    patch(
                        "quant_tick.exchanges.quicknode.trades.iter_trades",
                        return_value=[first, second],
                    ) as fetch,
                ):
                    api(symbol, start, end, retry=retry)
                    api(symbol, start, end, retry=True)
                fetch.assert_called_once_with("BTC", minute, self.end)
                saved = TradeData.objects.get(symbol=symbol)
                self.assertTrue(saved.ok)
                self.assertEqual(
                    len(saved.get_data_frame(FileData.RAW)), 4 if retry else 2
                )

    def test_hourly_retry_preserves_file_if_provider_history_is_unavailable(self):
        end = self.start + timedelta(hours=1)
        original = TradeData.write(
            self.symbol,
            self.start,
            end,
            self.candles,
            raw_trades=self.get_raw(
                self.start, price=Decimal(100), notional=Decimal(1)
            ),
        )[0]
        self.websocket_minute(1)
        with (
            patch.dict(os.environ, {"QUICKNODE_API_KEY": ""}),
            patch(
                "quant_tick.exchanges.api.candles_api",
                side_effect=AssertionError("full OHLC download"),
            ),
            patch("quant_tick.exchanges.quicknode.trades.iter_trades") as fetch,
        ):
            api(self.symbol, self.start, end, retry=True)
            original.refresh_from_db()
            self.assertFalse(original.ok)
            self.websocket_minute(2)
            api(self.symbol, self.start, end, retry=True)
            fetch.assert_not_called()
        saved = TradeData.objects.get(symbol=self.symbol)
        self.assertTrue(saved.ok)
        self.assertEqual(saved.frequency, 60)
        self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 3)

    def test_native_minute_between_gaps_is_not_replaced_by_vendor(self):
        self.websocket_minute(1)
        with patch(
            "quant_tick.exchanges.quicknode.trades.iter_trades",
            side_effect=[[self.vendor_minute(2)], [self.vendor_minute(0)]],
        ) as request:
            api(self.symbol, self.start, self.end)
        self.assertEqual(request.call_count, 2)
        windows = [
            (
                pd.Timestamp(call.args[1]),
                pd.Timestamp(call.args[2]),
            )
            for call in request.call_args_list
        ]
        self.assertEqual(
            windows,
            [
                (self.start + timedelta(minutes=2), self.end),
                (self.start, self.start + timedelta(minutes=1)),
            ],
        )
        rows = list(TradeData.objects.filter(symbol=self.symbol).order_by("timestamp"))
        self.assertEqual(
            [row.uid for row in rows],
            ["100:123456789", "native-1", "102:123456791"],
        )

    def test_empty_vendor_response_leaves_missing_history_available_for_next_pass(self):
        with patch(
            "quant_tick.exchanges.quicknode.trades.iter_trades", return_value=[]
        ) as request:
            with self.assertNoLogs("quant_tick", level="ERROR"):
                api(self.symbol, self.start, self.end)
                api(self.symbol, self.start, self.end, retry=True)
            self.assertFalse(TradeData.objects.filter(symbol=self.symbol).exists())
            (original,) = TradeData.write(
                self.symbol,
                self.start,
                self.start + timedelta(minutes=1),
                self.candles,
                raw_trades=self.get_raw(
                    self.start, price=Decimal(100), notional=Decimal(2)
                ),
            )
            with self.assertLogs("quant_tick", level="ERROR") as reports:
                api(self.symbol, self.start, self.end, retry=True)
        self.assertEqual(request.call_count, 3)
        self.assertEqual(len(reports.records), 1)
        self.assertEqual(reports.records[0].affected_minutes, 1)
        self.assertEqual(TradeData.objects.get(symbol=self.symbol), original)

    def test_provider_failure_preserves_native_progress_and_leaves_gap_retryable(self):
        self.websocket_minute(0)
        request = httpx2.Request("POST", "https://api.quicknode.com/sql/rest/v1/query")
        response = httpx2.Response(402, request=request)
        error = httpx2.HTTPStatusError(
            "credits exhausted", request=request, response=response
        )
        with (
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades",
                side_effect=error,
            ),
            self.assertRaises(httpx2.HTTPStatusError),
        ):
            api(self.symbol, self.start, self.end)
        stored = TradeData.objects.get(symbol=self.symbol)
        self.assertEqual(stored.timestamp, self.start)
        self.assertTrue(stored.ok)

    def test_history_boundary_stops_without_empty_success_or_trade_requests(self):
        with (
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.history_start",
                return_value=pd.Timestamp(self.end),
            ),
            patch("quant_tick.exchanges.quicknode.trades.iter_trades") as request,
        ):
            api(self.symbol, self.start, self.end)
        request.assert_not_called()
        self.assertFalse(TradeData.objects.filter(symbol=self.symbol).exists())

    def test_history_boundary_skips_older_gap_but_still_fills_later_gap(self):
        self.websocket_minute(1)
        with (
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.history_start",
                return_value=pd.Timestamp(self.start) + pd.Timedelta(minutes=1),
            ),
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades",
                return_value=[self.vendor_minute(2)],
            ) as request,
        ):
            api(self.symbol, self.start, self.end)
        request.assert_called_once()
        self.assertEqual(
            list(
                TradeData.objects.filter(symbol=self.symbol)
                .order_by("timestamp")
                .values_list("timestamp", flat=True)
            ),
            [self.start + timedelta(minutes=1), self.start + timedelta(minutes=2)],
        )

    @patch("quant_tick.exchanges.hyperliquid.candles.history_start", return_value=None)
    def test_partial_retry_keeps_daily_data_when_provider_fails_or_is_empty(
        self, _history
    ):
        day = self.start.replace(hour=0)
        for ok, retry in ((False, True), (None, RETRY_INDETERMINATE)):
            for fails in (True, False):
                with self.subTest(ok=ok, fails=fails):
                    symbol = self.get_symbol(
                        exchange=Exchange.HYPERLIQUID,
                        api_symbol="BTC",
                        symbol_type=SymbolType.PERPETUAL,
                    )
                    original = TradeData.write(
                        symbol,
                        day,
                        day + timedelta(days=1),
                        pd.DataFrame([]),
                        raw_trades=self.get_raw(
                            day, price=Decimal(100), notional=Decimal(1)
                        ),
                    )[0]
                    original.ok = ok
                    original.save(update_fields=["ok"])
                    filename, storage = (
                        original.raw_data.name,
                        original.raw_data.storage,
                    )
                    with storage.open(filename) as stream:
                        content = stream.read()
                    with patch(
                        "quant_tick.exchanges.quicknode.trades.iter_trades",
                        side_effect=RuntimeError("fetch unavailable")
                        if fails
                        else None,
                        return_value=[],
                    ):
                        if fails:
                            with self.assertRaisesRegex(
                                RuntimeError, "fetch unavailable"
                            ):
                                api(
                                    symbol,
                                    self.start,
                                    self.start + timedelta(minutes=1),
                                    retry=retry,
                                )
                        else:
                            api(
                                symbol,
                                self.start,
                                self.start + timedelta(minutes=1),
                                retry=retry,
                            )
                    self.assertTrue(TradeData.objects.filter(pk=original.pk).exists())
                    with storage.open(filename) as stream:
                        self.assertEqual(stream.read(), content)

    def test_both_partial_hour_boundaries_remain_eligible_for_repair(self):
        start = self.start + timedelta(minutes=15)
        end = start + timedelta(hours=1)
        with (
            patch(
                "quant_tick.exchanges.hyperliquid.controllers.native_hyperliquid_candles",
                return_value=pd.DataFrame(
                    {"notional": [Decimal(1)] * 60},
                    index=pd.date_range(start, periods=60, freq="min"),
                ),
            ),
            patch(
                "quant_tick.exchanges.quicknode.trades.iter_trades", return_value=[]
            ) as fetch,
        ):
            api(self.symbol, start, end)
        boundary = pd.Timestamp(start).ceil("h")
        self.assertEqual(
            [(c.args[1], c.args[2]) for c in fetch.call_args_list],
            [(boundary, end), (start, boundary)],
        )
