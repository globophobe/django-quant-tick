from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import patch

import httpx2
import pandas as pd
from django.db import OperationalError
from django.test import TestCase, override_settings
from django.urls import reverse

from quant_tick.constants import (
    RETRY_INDETERMINATE,
    Exchange,
    FileData,
    Frequency,
    TaskType,
)
from quant_tick.lib.download import ArchiveDownloadError
from quant_tick.models import CandleData, Symbol, TaskState, TimeBasedCandle, TradeData


@patch("quant_tick.views.aggregate_trades.api")
class AggregateTradeViewTest(TestCase):
    def setUp(self):
        super().setUp()
        self.symbols = {}
        for api_symbol in ("test-1", "test-2"):
            self.symbols[api_symbol] = Symbol.objects.create(
                exchange=Exchange.COINBASE,
                api_symbol=api_symbol,
            )
        Symbol.objects.create(
            exchange=Exchange.BINANCE,
            api_symbol="other-exchange",
        )

    def get_url(self, exchange: str = Exchange.COINBASE) -> str:
        return reverse("aggregate_trades", kwargs={"exchange": exchange})

    def create_trade_data(
        self,
        api_symbol: str = "test-1",
        timestamp: datetime = datetime(2026, 5, 1, tzinfo=UTC),
        frequency: Frequency = Frequency.MINUTE,
        ok: bool | None = True,
    ) -> TradeData:
        return TradeData.objects.create(
            symbol=self.symbols[api_symbol],
            timestamp=timestamp,
            frequency=frequency,
            ok=ok,
        )

    def test_get_with_exchange_processes_all_symbols(self, mock_api):
        def check_lease(symbol, *args, **kwargs):
            active = TaskState.objects.filter(
                task_type=TaskType.AGGREGATE_TRADES, lock_token__isnull=False
            )
            self.assertEqual(
                list(active.values_list("api_symbol", flat=True)), [symbol.api_symbol]
            )

        mock_api.side_effect = check_lease
        response = self.client.get(self.get_url())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_api.call_count, 4)
        self.assertEqual(
            [
                (call.args[0].api_symbol, call.args[3])
                for call in mock_api.call_args_list
            ],
            [
                ("test-1", RETRY_INDETERMINATE),
                ("test-1", False),
                ("test-2", RETRY_INDETERMINATE),
                ("test-2", False),
            ],
        )
        self.assertTrue(
            all(
                callable(call.kwargs["assert_lease_owned"])
                for call in mock_api.call_args_list
            )
        )
        task_states = TaskState.objects.filter(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
        ).order_by("api_symbol")
        self.assertEqual(
            [task_state.api_symbol for task_state in task_states],
            ["test-1", "test-2"],
        )
        for task_state in task_states:
            self.assertEqual(task_state.recent_error_count, 0)
            self.assertIsNone(task_state.next_fetch_at)
            self.assertIsNone(task_state.locked_until)
        self.assertFalse(
            TaskState.objects.filter(
                task_type=TaskType.AGGREGATE_TRADES,
                exchange=Exchange.COINBASE,
                api_symbol="",
            ).exists()
        )

    def test_market_lease_covers_every_storage_configuration(self, mock_api):
        first = self.symbols["test-1"]
        other = Symbol.objects.create(
            exchange=first.exchange, api_symbol=first.api_symbol, save_aggregated=True
        )
        leases = []

        def record(*args, **kwargs):
            leases.append(
                TaskState.objects.get(task_type=TaskType.AGGREGATE_TRADES).lock_token
            )

        mock_api.side_effect = record
        with patch(
            "quant_tick.views.aggregate_trades.aggregate_candle_data"
        ) as callback:
            response = self.client.get(self.get_url(), {"api_symbol": first.api_symbol})
        self.assertEqual(response.status_code, 200)
        self.assertCountEqual(
            [(item.args[0], item.args[3]) for item in mock_api.call_args_list],
            [
                (symbol, retry)
                for symbol in (first, other)
                for retry in (RETRY_INDETERMINATE, False)
            ],
        )
        self.assertEqual(len(set(leases)), 1)
        self.assertNotIn(None, leases)
        callback.assert_called_once_with(
            [{"exchange": first.exchange, "api_symbol": first.api_symbol}]
        )

    def test_get_floors_time_ago_start_to_day_boundary(self, mock_api):
        now = datetime(2026, 5, 2, 0, 10, 42, tzinfo=UTC)
        with patch(
            "quant_tick.views.aggregate_trades.get_current_time", return_value=now
        ):
            response = self.client.get(
                self.get_url(),
                {"time_ago": "7d", "api_symbol": "test-1"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_api.call_count, 2)
        _symbol, retry_from, retry_to, retry = mock_api.call_args_list[0].args
        self.assertEqual(retry_from, datetime(2026, 5, 1, 23, 10, tzinfo=UTC))
        self.assertEqual(retry_to, datetime(2026, 5, 2, 0, 10, tzinfo=UTC))
        self.assertEqual(retry, RETRY_INDETERMINATE)
        _symbol, timestamp_from, timestamp_to, retry = mock_api.call_args_list[1].args
        self.assertEqual(timestamp_from, datetime(2026, 4, 25, tzinfo=UTC))
        self.assertEqual(timestamp_to, datetime(2026, 5, 2, 0, 10, tzinfo=UTC))
        self.assertFalse(retry)
        self.assertTrue(response.json()["ok"])
        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
        )
        self.assertIsNone(task_state.locked_until)

    def test_get_ignores_retry_query_param(self, mock_api):
        now = datetime(2026, 5, 2, 0, 10, 42, tzinfo=UTC)
        with patch(
            "quant_tick.views.aggregate_trades.get_current_time", return_value=now
        ):
            response = self.client.get(
                self.get_url(),
                {"time_ago": "7d", "api_symbol": "test-1", "retry": "true"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_api.call_count, 2)
        _symbol, retry_from, retry_to, retry = mock_api.call_args_list[0].args
        self.assertEqual(retry_from, datetime(2026, 5, 1, 23, 10, tzinfo=UTC))
        self.assertEqual(retry_to, datetime(2026, 5, 2, 0, 10, tzinfo=UTC))
        self.assertEqual(retry, RETRY_INDETERMINATE)
        _symbol, timestamp_from, timestamp_to, retry = mock_api.call_args_list[1].args
        self.assertEqual(timestamp_from, datetime(2026, 4, 25, tzinfo=UTC))
        self.assertEqual(timestamp_to, datetime(2026, 5, 2, 0, 10, tzinfo=UTC))
        self.assertFalse(retry)
        self.assertTrue(response.json()["ok"])

    @override_settings(
        STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
    )
    def test_committed_trade_repair_survives_a_failed_workflow(self, mock_api):
        now = datetime(2026, 5, 2, 0, 10, 42, tzinfo=UTC)
        start = pd.Timestamp("2026-05-01T23:55Z")
        end = start + pd.Timedelta(minutes=1)
        symbol = self.symbols["test-1"]
        symbol.save_raw = True
        symbol.save(update_fields=["save_raw"])
        candle = TimeBasedCandle.objects.create(
            symbol=symbol, json_data={"source_data": FileData.RAW, "window": "1min"}
        )

        def save(price):
            frame = pd.DataFrame(
                [
                    {
                        "timestamp": start,
                        "uid": "1",
                        "nanoseconds": 0,
                        "price": Decimal(price),
                        "volume": Decimal(price),
                        "notional": Decimal(1),
                        "tickRule": 1,
                    }
                ]
            )
            reference = frame.set_index("timestamp")[["volume", "notional"]]
            return TradeData.write(symbol, start, end, reference, raw_trades=frame)[0]

        row = save(100)
        candle.candles(start, end)
        TradeData.objects.filter(pk=row.pk).update(ok=None)
        calls = 0

        def collect(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                save(125)
            else:
                raise httpx2.RemoteProtocolError("interrupted after repair")

        mock_api.side_effect = collect
        with (
            patch(
                "quant_tick.views.aggregate_trades.get_current_time", return_value=now
            ),
            patch(
                "quant_tick.services.aggregate_candles.get_current_time",
                return_value=now,
            ),
        ):
            with (
                self.assertLogs("django.request", level="ERROR"),
                self.assertRaises(httpx2.RemoteProtocolError),
            ):
                self.client.get(
                    self.get_url(), {"time_ago": "7d", "api_symbol": "test-1"}
                )
            candle.refresh_from_db()
            self.assertFalse(CandleData.objects.filter(candle=candle).exists())
            self.assertTrue(TradeData.objects.get(symbol=symbol).ok)
            # No failed row remains and no new trade write is needed on retry.
            mock_api.side_effect = None
            response = self.client.get(
                self.get_url(),
                {"time_ago": "7d", "api_symbol": "test-1"},
            )

        self.assertEqual(response.status_code, 200)
        candle.refresh_from_db()
        self.assertEqual(CandleData.objects.get(candle=candle).close, 125)

    def test_get_skips_when_task_is_backed_off(self, mock_api):
        TaskState.objects.create(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
            next_fetch_at=datetime(2099, 1, 1, tzinfo=UTC),
        )

        response = self.client.get(self.get_url(), {"api_symbol": "test-1"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["skipped"], "backoff")
        mock_api.assert_not_called()

    def test_get_skips_when_task_is_locked(self, mock_api):
        TaskState.objects.create(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
            locked_until=datetime(2099, 1, 1, tzinfo=UTC),
        )

        response = self.client.get(self.get_url(), {"api_symbol": "test-1"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["skipped"], "locked")
        mock_api.assert_not_called()

    def test_get_with_exchange_skips_locked_symbol(self, mock_api):
        TaskState.objects.create(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
            locked_until=datetime(2099, 1, 1, tzinfo=UTC),
        )

        response = self.client.get(self.get_url())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_api.call_count, 2)
        self.assertEqual(mock_api.call_args.args[0].api_symbol, "test-2")

    def test_get_marks_error_when_collection_fails(self, mock_api):
        mock_api.side_effect = [None, RuntimeError("boom")]

        with (
            self.assertLogs("django.request", level="ERROR"),
            self.assertRaises(RuntimeError),
        ):
            self.client.get(self.get_url())

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
        )
        self.assertEqual(task_state.recent_error_count, 1)
        self.assertIsNone(task_state.locked_until)

    def test_get_marks_transport_error_without_backoff(self, mock_api):
        mock_api.side_effect = httpx2.RemoteProtocolError("server disconnected")

        with (
            self.assertLogs("django.request", level="ERROR"),
            self.assertRaises(httpx2.RemoteProtocolError),
        ):
            self.client.get(self.get_url())

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
        )
        self.assertEqual(task_state.recent_error_count, 1)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)

    def test_get_marks_transient_task_error_without_backoff(self, mock_api):
        mock_api.side_effect = OperationalError("server closed the connection")

        with (
            self.assertLogs("django.request", level="ERROR"),
            self.assertRaises(OperationalError),
        ):
            self.client.get(self.get_url())

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
        )
        self.assertEqual(task_state.recent_error_count, 1)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)

    def test_get_skips_http_530_without_backoff(self, mock_api):
        request = httpx2.Request("GET", "https://example.test/trades")
        response = httpx2.Response(530, request=request)
        mock_api.side_effect = httpx2.HTTPStatusError(
            "Server error",
            request=request,
            response=response,
        )

        with self.assertLogs("quant_tick.views.aggregate_trades", level="WARNING"):
            view_response = self.client.get(
                self.get_url(),
                {"api_symbol": "test-1"},
            )

        self.assertEqual(view_response.status_code, 200)
        self.assertEqual(view_response.json(), {"ok": True})
        self.assertEqual(mock_api.call_count, 1)
        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
        )
        self.assertEqual(task_state.recent_error_count, 0)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)

    def test_get_does_not_mark_error_for_archive_download_failure(self, mock_api):
        mock_api.side_effect = ArchiveDownloadError("archive boom")

        with (
            self.assertLogs("django.request", level="ERROR"),
            self.assertRaises(ArchiveDownloadError),
        ):
            self.client.get(self.get_url())

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_TRADES,
            exchange=Exchange.COINBASE,
            api_symbol="test-1",
        )
        self.assertEqual(task_state.recent_error_count, 0)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)
