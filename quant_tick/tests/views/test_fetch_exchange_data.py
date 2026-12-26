import os
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx2
from django.db import OperationalError
from django.test import TestCase
from django.urls import reverse

from quant_tick.constants import Exchange, SymbolType, TaskType
from quant_tick.models import Symbol, TaskState


class FetchExchangeDataViewTest(TestCase):
    def setUp(self):
        super().setUp()
        perpetual_stats_patcher = patch(
            "quant_tick.views.fetch_exchange_data.fetch_symbol_perpetual_stats"
        )
        self.mock_perpetual_stats = perpetual_stats_patcher.start()
        self.addCleanup(perpetual_stats_patcher.stop)

    @classmethod
    def setUpTestData(cls):
        Symbol.objects.create(
            exchange=Exchange.BINANCE,
            api_symbol="BTCUSDT",
            symbol_type=SymbolType.SPOT,
        )
        Symbol.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="4h",
        )
        Symbol.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="ETH",
            symbol_type=SymbolType.SPOT,
        )
        Symbol.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="SOL",
            symbol_type=SymbolType.SPOT,
            exchange_candle_resolution="1h",
        )
        Symbol.objects.create(
            exchange=Exchange.BITFINEX,
            api_symbol="tBTCF0:USTF0",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="1h",
        )
        Symbol.objects.create(
            exchange=Exchange.BINANCE_FUTURES,
            api_symbol="BTCUSDT",
            symbol_type=SymbolType.PERPETUAL,
        )
        Symbol.objects.create(
            exchange=Exchange.BYBIT_LINEAR,
            api_symbol="BTCUSDT",
            symbol_type=SymbolType.PERPETUAL,
        )
        Symbol.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="BTC-USD",
            symbol_type=SymbolType.SPOT,
            exchange_candle_resolution="1d",
        )
        Symbol.objects.create(
            exchange=Exchange.DERIBIT,
            api_symbol="BTC-PERPETUAL",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="8h",
        )

    def get_url(self) -> str:
        return reverse("fetch_exchange_data")

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    @patch("quant_tick.views.fetch_exchange_data.collect_snapshot")
    def test_phoenix_snapshot_backoff_leaves_native_collection_runnable(
        self, snapshot, funding, candles
    ):
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="8h",
        )
        query = {"exchange": symbol.exchange}
        snapshot.side_effect = [ValueError("snapshot is stale"), None]
        now = datetime(2026, 5, 2, 16, 0, 5, tzinfo=UTC)
        with patch("django.utils.timezone.now", return_value=now) as clock:
            with self.assertLogs("quant_tick.views.fetch_exchange_data", level="ERROR"):
                first = self.client.get(self.get_url(), query).json()
            self.assertFalse(first["ok"])
            self.assertEqual(first["failed"], 1)
            self.assertEqual(first["funding"], 1)
            self.assertEqual(first["exchange_candles"], 1)
            self.assertEqual(first["perpetual_stats"], 0)
            self.mock_perpetual_stats.assert_not_called()

            clock.return_value = now + timedelta(minutes=1)
            second = self.client.get(self.get_url(), query).json()
            self.assertEqual(second["skipped"], 1)
            self.assertEqual((funding.call_count, candles.call_count), (2, 2))
            snapshot.assert_called_once()
            self.mock_perpetual_stats.assert_not_called()
            stats = TaskState.objects.get(task_type=TaskType.FETCH_PERPETUAL_STATS)
            self.assertEqual(stats.next_fetch_at, now + timedelta(minutes=10))
            self.assertIsNone(stats.lock_token)
            self.assertEqual(stats.recent_error_count, 1)

            clock.return_value = stats.next_fetch_at
            third = self.client.get(self.get_url(), query).json()
            self.assertTrue(third["ok"])
            self.assertEqual(third["perpetual_stats"], 1)
            self.assertEqual(snapshot.call_count, 2)
            self.mock_perpetual_stats.assert_called_once()
            stats.refresh_from_db()
            self.assertEqual(stats.recent_error_count, 0)
            self.assertIsNone(stats.next_fetch_at)

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": "test-key"})
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_statistics_failure_and_lock_do_not_hold_native_lease(
        self, funding, candles
    ):
        query = {"exchange": Exchange.HYPERLIQUID, "api_symbol": "BTC"}
        overlapping = []

        def fail_during_next_run(*args, assert_lease_owned):
            overlapping.append(self.client.get(self.get_url(), query).json())
            assert_lease_owned()
            raise ValueError("missing price context")

        self.mock_perpetual_stats.side_effect = fail_during_next_run
        with self.assertLogs("quant_tick.views.fetch_exchange_data", level="ERROR"):
            first = self.client.get(self.get_url(), query).json()
        self.assertFalse(first["ok"])
        self.assertEqual(overlapping[0]["skipped"], 1)
        self.assertEqual((funding.call_count, candles.call_count), (2, 2))
        after_failure = self.client.get(self.get_url(), query).json()
        self.assertEqual(after_failure["skipped"], 1)
        self.assertEqual((funding.call_count, candles.call_count), (3, 3))
        self.mock_perpetual_stats.assert_called_once()
        for task in (TaskType.FETCH_FUNDING, TaskType.FETCH_EXCHANGE_CANDLES):
            native = TaskState.objects.get(task_type=task)
            self.assertIsNone(native.next_fetch_at)
            self.assertEqual(native.recent_error_count, 0)
            self.assertIsNone(native.lock_token)
        stats = TaskState.objects.get(task_type=TaskType.FETCH_PERPETUAL_STATS)
        self.assertIsNotNone(stats.next_fetch_at)
        self.assertIsNone(stats.lock_token)

    def test_optional_positioning_runs_after_native_data_and_only_with_key(self):
        for key in ("", "test-key"):
            events = []
            with (
                self.subTest(configured=bool(key)),
                patch.dict(os.environ, {"QUICKNODE_API_KEY": key}),
                patch(
                    "quant_tick.views.fetch_exchange_data.fetch_symbol_funding",
                    side_effect=lambda *a, events=events, **kw: events.append(
                        "funding"
                    ),
                ),
                patch(
                    "quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles",
                    side_effect=lambda *a, events=events, **kw: events.append(
                        "candles"
                    ),
                ),
                patch(
                    "quant_tick.views.fetch_exchange_data.fetch_symbol_perpetual_stats",
                    side_effect=lambda *a, events=events, **kw: events.append(
                        "positioning"
                    ),
                ),
            ):
                counts = self.client.get(
                    self.get_url(),
                    {"exchange": Exchange.HYPERLIQUID, "api_symbol": "BTC"},
                ).json()
            self.assertEqual(
                events, ["funding", "candles"] + (["positioning"] if key else [])
            )
            self.assertEqual(counts["perpetual_stats"], int(bool(key)))
            self.assertEqual(
                TaskState.objects.filter(
                    task_type=TaskType.FETCH_PERPETUAL_STATS
                ).exists(),
                bool(key),
            )

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_collection_selects_only_active_symbols(self, mock_funding):
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="ETH",
            symbol_type=SymbolType.PERPETUAL,
            is_active=False,
        )
        order = []
        self.mock_perpetual_stats.side_effect = lambda *a, **kw: order.append("history")
        with patch(
            "quant_tick.views.fetch_exchange_data.collect_snapshot",
            side_effect=lambda *a, **kw: order.append("snapshot"),
        ) as snapshot:
            response = self.client.get(self.get_url(), {"exchange": Exchange.PHOENIX})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["funding"], 1)
        self.assertEqual(response.json()["perpetual_stats"], 1)
        mock_funding.assert_called_once()
        self.assertEqual(mock_funding.call_args.args[0], symbol)
        self.assertTrue(callable(mock_funding.call_args.kwargs["assert_lease_owned"]))
        self.assertEqual(order, ["snapshot", "history"])
        snapshot.assert_called_once()
        self.assertEqual(snapshot.call_args.args, (symbol,))
        self.assertTrue(callable(snapshot.call_args.kwargs["assert_lease_owned"]))

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_get_fetches_supported_exchange_data(self, mock_funding, mock_candles):
        Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="8h",
        )
        current_time = datetime(2026, 5, 2, 0, 0, 5, 123000, tzinfo=UTC)
        with patch(
            "quant_tick.views.fetch_exchange_data.get_current_time",
            return_value=current_time,
        ):
            response = self.client.get(self.get_url())

        self.assertEqual(response.status_code, 200)
        data = response.json()
        funding = {
            (Exchange.BINANCE_FUTURES, "BTCUSDT"),
            (Exchange.BITFINEX, "tBTCF0:USTF0"),
            (Exchange.BYBIT_LINEAR, "BTCUSDT"),
            (Exchange.DERIBIT, "BTC-PERPETUAL"),
            (Exchange.HYPERLIQUID, "BTC"),
            (Exchange.PHOENIX, "BTC"),
        }
        stats = {
            (Exchange.BINANCE_FUTURES, "BTCUSDT"),
            (Exchange.BYBIT_LINEAR, "BTCUSDT"),
            (Exchange.PHOENIX, "BTC"),
        }
        candles = {
            (Exchange.BITFINEX, "tBTCF0:USTF0"): "1h",
            (Exchange.COINBASE, "BTC-USD"): "1d",
            (Exchange.DERIBIT, "BTC-PERPETUAL"): "8h",
            (Exchange.HYPERLIQUID, "BTC"): "4h",
            (Exchange.HYPERLIQUID, "SOL"): "1h",
            (Exchange.PHOENIX, "BTC"): "8h",
        }
        completed_minute = datetime(2026, 5, 2, 0, 0, tzinfo=UTC)
        for field, fetch, expected, end in (
            ("funding", mock_funding, funding, current_time),
            ("perpetual_stats", self.mock_perpetual_stats, stats, current_time),
            ("exchange_candles", mock_candles, candles.keys(), completed_minute),
        ):
            with self.subTest(field=field):
                self.assertEqual(data[field], len(expected))
                collected = []
                for call in fetch.call_args_list:
                    symbol = call.args[0]
                    collected.append((symbol.exchange, symbol.api_symbol))
                    self.assertEqual(call.args[2], end)
                    self.assertTrue(callable(call.kwargs["assert_lease_owned"]))
                self.assertCountEqual(collected, expected)

        for call in mock_candles.call_args_list:
            symbol = call.args[0]
            self.assertEqual(
                call.kwargs["resolution"], candles[symbol.exchange, symbol.api_symbol]
            )

        configured = funding | candles.keys()
        exchanges = sorted({exchange for exchange, _ in configured})
        self.assertEqual(list(data["exchanges"]), exchanges)
        for task, markets in (
            (TaskType.FETCH_FUNDING, funding),
            (TaskType.FETCH_EXCHANGE_CANDLES, candles),
            (TaskType.FETCH_PERPETUAL_STATS, stats),
        ):
            states = TaskState.objects.filter(task_type=task)
            self.assertCountEqual(states.values_list("exchange", "api_symbol"), markets)
        for state in TaskState.objects.all():
            self.assertEqual(state.recent_error_count, 0)
            self.assertIsNone(state.locked_until)

    def test_get_rejects_exchange_without_configured_data(self):
        response = self.client.get(self.get_url(), {"exchange": Exchange.BINANCE})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json(),
            {"error": "Exchange data is not configured for this exchange."},
        )

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_get_fetches_funding_only_for_binance_futures(
        self,
        mock_funding,
        mock_candles,
    ):
        response = self.client.get(
            self.get_url(),
            {"exchange": Exchange.BINANCE_FUTURES},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["funding"], 1)
        self.assertEqual(response.json()["perpetual_stats"], 1)
        self.assertEqual(response.json()["exchange_candles"], 0)
        mock_funding.assert_called_once()
        self.mock_perpetual_stats.assert_called_once()
        mock_candles.assert_not_called()

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_get_fetches_bitfinex_perp_funding_and_exchange_candles(
        self,
        mock_funding,
        mock_candles,
    ):
        response = self.client.get(self.get_url(), {"exchange": Exchange.BITFINEX})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["funding"], 1)
        self.assertEqual(response.json()["perpetual_stats"], 0)
        self.assertEqual(response.json()["exchange_candles"], 1)
        mock_funding.assert_called_once()
        self.assertEqual(mock_funding.call_args.args[0].api_symbol, "tBTCF0:USTF0")
        mock_candles.assert_called_once()
        self.assertEqual(mock_candles.call_args.args[0].api_symbol, "tBTCF0:USTF0")
        self.assertEqual(mock_candles.call_args.kwargs["resolution"], "1h")

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_get_fetches_spot_exchange_candles(self, mock_funding, mock_candles):
        response = self.client.get(self.get_url(), {"exchange": Exchange.COINBASE})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["funding"], 0)
        self.assertEqual(response.json()["perpetual_stats"], 0)
        self.assertEqual(response.json()["exchange_candles"], 1)
        mock_funding.assert_not_called()
        mock_candles.assert_called_once()
        self.assertEqual(mock_candles.call_args.args[0].api_symbol, "BTC-USD")
        self.assertEqual(mock_candles.call_args.kwargs["resolution"], "1d")

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_funding_backoff_defers_stats_only_for_its_market(
        self, mock_funding, mock_candles
    ):
        TaskState.objects.create(
            task_type=TaskType.FETCH_FUNDING,
            exchange=Exchange.BINANCE_FUTURES,
            api_symbol="BTCUSDT",
            next_fetch_at=datetime(2099, 1, 1, tzinfo=UTC),
        )

        response = self.client.get(self.get_url())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["skipped"], 1)
        self.assertEqual(response.json()["funding"], 4)
        self.assertEqual(response.json()["perpetual_stats"], 1)
        funding_symbols = {
            (call.args[0].exchange, call.args[0].api_symbol)
            for call in mock_funding.call_args_list
        }
        self.assertEqual(
            funding_symbols,
            {
                (Exchange.BITFINEX, "tBTCF0:USTF0"),
                (Exchange.BYBIT_LINEAR, "BTCUSDT"),
                (Exchange.DERIBIT, "BTC-PERPETUAL"),
                (Exchange.HYPERLIQUID, "BTC"),
            },
        )
        self.assertEqual(mock_candles.call_count, 5)

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_get_marks_failed_symbol_without_stopping_others(
        self,
        mock_funding,
        mock_candles,
    ):
        def funding_side_effect(symbol, *_args, **_kwargs):
            if symbol.api_symbol == "BTC":
                raise RuntimeError("boom")

        mock_funding.side_effect = funding_side_effect

        with self.assertLogs("quant_tick.views.fetch_exchange_data", level="ERROR"):
            response = self.client.get(self.get_url())

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ok"])
        self.assertEqual(response.json()["failed"], 1)
        self.assertEqual(response.json()["funding"], 4)
        self.assertEqual(response.json()["exchange_candles"], 5)
        failed_task = TaskState.objects.get(
            task_type=TaskType.FETCH_FUNDING,
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
        )
        self.assertEqual(failed_task.recent_error_count, 1)
        self.assertIsNone(failed_task.locked_until)
        self.assertTrue(
            TaskState.objects.filter(
                task_type=TaskType.FETCH_EXCHANGE_CANDLES,
                exchange=Exchange.COINBASE,
                api_symbol="BTC-USD",
            ).exists()
        )

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": "test-key"})
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_locked_native_task_does_not_block_the_other_feed(self, funding, candles):
        query = {"exchange": Exchange.HYPERLIQUID, "api_symbol": "BTC"}
        symbol = Symbol.objects.get(**query)
        for task, blocked, available in (
            (TaskType.FETCH_FUNDING, funding, candles),
            (TaskType.FETCH_EXCHANGE_CANDLES, candles, funding),
        ):
            with self.subTest(task=task):
                state = TaskState.for_symbol(task, symbol)
                self.assertTrue(state.acquire())
                blocked.reset_mock()
                available.reset_mock()
                response = self.client.get(self.get_url(), query).json()
                self.assertEqual(response["skipped"], 1)
                blocked.assert_not_called()
                available.assert_called_once()
                self.mock_perpetual_stats.assert_not_called()
                token = state.lock_token
                state.refresh_from_db()
                self.assertEqual(state.lock_token, token)
                state.release()

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_funding_heartbeat_error_leaves_both_candle_tasks_runnable(
        self, funding, candles
    ):
        with (
            patch(
                "quant_tick.services.task_lease.renew_task_lease",
                side_effect=[OperationalError("connection lost"), None, None],
            ),
            self.assertLogs("quant_tick.views.fetch_exchange_data", level="ERROR"),
        ):
            response = self.client.get(
                self.get_url(), {"exchange": Exchange.HYPERLIQUID}
            )

        self.assertEqual(response.json()["failed"], 1)
        self.assertEqual(response.json()["exchange_candles"], 2)
        funding.assert_not_called()
        self.assertCountEqual(
            [call.args[0].api_symbol for call in candles.call_args_list], ["BTC", "SOL"]
        )
        state = TaskState.objects.get(task_type=TaskType.FETCH_FUNDING)
        self.assertIsNone(state.lock_token)
        self.assertEqual(state.recent_error_count, 1)
        self.assertIsNone(state.next_fetch_at)

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_get_skips_http_530_without_backoff(
        self,
        mock_funding,
        mock_candles,
    ):
        request = httpx2.Request("GET", "https://example.test/trades")
        response = httpx2.Response(530, request=request)
        mock_funding.side_effect = httpx2.HTTPStatusError(
            "Server error",
            request=request,
            response=response,
        )

        with self.assertLogs("quant_tick.views.fetch_exchange_data", level="WARNING"):
            response = self.client.get(
                self.get_url(),
                {"exchange": Exchange.BINANCE_FUTURES},
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ok"])
        self.assertEqual(response.json()["failed"], 1)
        task_state = TaskState.objects.get(
            task_type=TaskType.FETCH_FUNDING,
            exchange=Exchange.BINANCE_FUTURES,
            api_symbol="BTCUSDT",
        )
        self.assertEqual(task_state.recent_error_count, 0)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)

    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_exchange_candles")
    @patch("quant_tick.views.fetch_exchange_data.fetch_symbol_funding")
    def test_get_marks_transient_task_error_without_backoff(
        self,
        mock_funding,
        mock_candles,
    ):
        mock_funding.side_effect = OperationalError("server closed the connection")

        with self.assertLogs("quant_tick.views.fetch_exchange_data", level="ERROR"):
            response = self.client.get(
                self.get_url(),
                {"exchange": Exchange.BINANCE_FUTURES},
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ok"])
        self.assertEqual(response.json()["failed"], 1)
        task_state = TaskState.objects.get(
            task_type=TaskType.FETCH_FUNDING,
            exchange=Exchange.BINANCE_FUTURES,
            api_symbol="BTCUSDT",
        )
        self.assertEqual(task_state.recent_error_count, 1)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)
