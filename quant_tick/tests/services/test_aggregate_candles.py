from datetime import UTC, datetime
from unittest.mock import patch
from uuid import uuid4

from django.db import OperationalError
from django.test import TestCase

from quant_tick.constants import Exchange, TaskType
from quant_tick.controllers.candles import AggregationConflict
from quant_tick.models import Candle, Symbol, TaskState
from quant_tick.services.aggregate_candles import (
    DEFAULT_TIMESTAMP_FROM,
    aggregate_candle_data,
)
from quant_tick.services.task_lease import (
    TaskLeaseLost,
    clear_task_recent_error,
)


class AggregateCandleServiceTest(TestCase):
    def setUp(self):
        super().setUp()
        self.symbol = Symbol.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="test",
        )

    def test_aggregate_processes_all_candles(self):
        order = []
        other = Symbol.objects.create(
            exchange=self.symbol.exchange,
            api_symbol=self.symbol.api_symbol,
            save_aggregated=True,
        )
        candles = [
            Candle.objects.create(symbol=symbol)
            for symbol in (self.symbol, self.symbol, other)
        ]

        def on_candles(candle, *_args, **_kwargs):
            order.append(candle.code_name)

        with patch(
            "quant_tick.models.candles.Candle.candles",
            autospec=True,
            side_effect=on_candles,
        ) as mock_candles:
            response = aggregate_candle_data([{}])

        self.assertEqual(response, {"ok": True, "processed": 3})
        self.assertEqual(mock_candles.call_count, 3)
        self.assertCountEqual(order, [c.code_name for c in candles])
        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_CANDLES,
            exchange=Exchange.COINBASE,
            api_symbol="test",
        )
        self.assertEqual(task_state.recent_error_count, 0)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)
        self.assertIsNone(task_state.lock_token)
        self.assertFalse(
            TaskState.objects.filter(
                task_type=TaskType.AGGREGATE_CANDLES,
                api_symbol="",
            ).exists()
        )

    def test_aggregate_scopes_by_exchange(self):
        coinbase = Candle.objects.create(symbol=self.symbol)
        binance_symbol = Symbol.objects.create(
            exchange=Exchange.BINANCE,
            api_symbol="other-test",
        )
        Candle.objects.create(symbol=binance_symbol)
        order = []

        def on_candles(candle, *_args, **_kwargs):
            order.append(candle.code_name)

        with patch(
            "quant_tick.models.candles.Candle.candles",
            autospec=True,
            side_effect=on_candles,
        ) as mock_candles:
            response = aggregate_candle_data([{"exchange": Exchange.COINBASE}])

        self.assertEqual(response, {"ok": True, "processed": 1})
        self.assertEqual(mock_candles.call_count, 1)
        self.assertEqual(order, [coinbase.code_name])

    def test_aggregate_scopes_by_api_symbol(self):
        coinbase = Candle.objects.create(symbol=self.symbol)
        other_symbol = Symbol.objects.create(
            exchange=Exchange.COINBASE,
            api_symbol="other-test",
        )
        Candle.objects.create(symbol=other_symbol)
        order = []

        def on_candles(candle, *_args, **_kwargs):
            order.append(candle.code_name)

        with patch(
            "quant_tick.models.candles.Candle.candles",
            autospec=True,
            side_effect=on_candles,
        ) as mock_candles:
            response = aggregate_candle_data(
                [{"exchange": Exchange.COINBASE, "api_symbol": "test"}]
            )

        self.assertEqual(response, {"ok": True, "processed": 1})
        self.assertEqual(mock_candles.call_count, 1)
        self.assertEqual(order, [coinbase.code_name])

    def test_aggregate_defaults_to_tail_forward_start(self):
        Candle.objects.create(symbol=self.symbol)
        now = datetime(2026, 5, 9, 12, 30, 45, tzinfo=UTC)

        with (
            patch(
                "quant_tick.services.aggregate_candles.get_current_time",
                return_value=now,
            ),
            patch("quant_tick.models.candles.Candle.candles") as mock_candles,
        ):
            response = aggregate_candle_data(
                [{"exchange": Exchange.COINBASE, "api_symbol": "test"}]
            )

        self.assertEqual(response, {"ok": True, "processed": 1})
        timestamp_from, timestamp_to, retry = mock_candles.call_args.args
        self.assertEqual(timestamp_from, DEFAULT_TIMESTAMP_FROM)
        self.assertEqual(timestamp_to, datetime(2026, 5, 9, 12, 30, tzinfo=UTC))
        self.assertFalse(retry)

    def test_aggregate_retries_from_explicit_timestamp(self):
        Candle.objects.create(symbol=self.symbol)
        now = datetime(2026, 5, 9, 12, 30, 45, tzinfo=UTC)

        with (
            patch(
                "quant_tick.services.aggregate_candles.get_current_time",
                return_value=now,
            ),
            patch("quant_tick.models.candles.Candle.candles") as mock_candles,
        ):
            response = aggregate_candle_data(
                [
                    {
                        "exchange": Exchange.COINBASE,
                        "api_symbol": "test",
                        "timestamp_from": datetime(2026, 5, 9, 11, 42, tzinfo=UTC),
                    }
                ]
            )

        self.assertEqual(response, {"ok": True, "processed": 1})
        timestamp_from, timestamp_to, retry = mock_candles.call_args.args
        self.assertEqual(timestamp_from, datetime(2026, 5, 9, 11, 0, tzinfo=UTC))
        self.assertEqual(timestamp_to, datetime(2026, 5, 9, 12, 30, tzinfo=UTC))
        self.assertTrue(retry)

    def test_second_acquisition_failure_leaves_first_symbol_available(self):
        candle = Candle.objects.create(symbol=self.symbol)
        other = Symbol.objects.create(exchange=Exchange.COINBASE, api_symbol="other")
        Candle.objects.create(symbol=other)
        acquire = TaskState.acquire

        def fail_second(state):
            if state.api_symbol == other.api_symbol:
                raise OperationalError("second acquisition failed")
            return acquire(state)

        with (
            patch.object(TaskState, "acquire", fail_second),
            patch.object(Candle, "candles", autospec=True) as collect,
            self.assertRaisesRegex(OperationalError, "second acquisition failed"),
        ):
            aggregate_candle_data([{"api_symbol": "test"}, {"api_symbol": "other"}])

        first = TaskState.objects.get(api_symbol=self.symbol.api_symbol)
        self.assertIsNone(first.lock_token)
        self.assertIsNone(first.locked_until)
        collect.assert_called_once()
        self.assertEqual(collect.call_args.args[0], candle)

    def test_overlapping_payloads_process_each_symbol_once_with_its_first_range(self):
        Candle.objects.create(symbol=self.symbol)
        binance_symbol = Symbol.objects.create(
            exchange=Exchange.BINANCE,
            api_symbol="BTCUSDT",
        )
        Candle.objects.create(symbol=binance_symbol)
        now = datetime(2026, 5, 9, 12, 30, 45, tzinfo=UTC)

        with (
            patch(
                "quant_tick.services.aggregate_candles.get_current_time",
                return_value=now,
            ),
            patch("quant_tick.models.candles.Candle.candles") as mock_candles,
        ):
            response = aggregate_candle_data(
                [
                    {
                        "exchange": Exchange.COINBASE,
                        "api_symbol": "test",
                        "timestamp_from": datetime(2026, 5, 9, 11, tzinfo=UTC),
                    },
                    {
                        "exchange": Exchange.BINANCE,
                        "api_symbol": "BTCUSDT",
                    },
                    {},
                ]
            )

        self.assertEqual(response, {"ok": True, "processed": 2})
        self.assertEqual(
            [call.args[2] for call in mock_candles.call_args_list], [True, False]
        )

    def test_heartbeat_start_failure_releases_the_lease_and_records_the_error(self):
        Candle.objects.create(symbol=self.symbol)
        with (
            patch(
                "quant_tick.services.task_lease.Thread.start",
                side_effect=RuntimeError("cannot start"),
            ),
            patch.object(Candle, "candles") as collect,
            self.assertRaisesRegex(RuntimeError, "cannot start"),
        ):
            aggregate_candle_data([{}])

        collect.assert_not_called()
        state = TaskState.objects.get(api_symbol=self.symbol.api_symbol)
        self.assertIsNone(state.lock_token)
        self.assertIsNone(state.locked_until)
        self.assertEqual(state.recent_error_count, 1)
        self.assertIsNotNone(state.next_fetch_at)

    def test_aggregate_skips_when_task_is_backed_off(self):
        Candle.objects.create(symbol=self.symbol)
        TaskState.objects.create(
            task_type=TaskType.AGGREGATE_CANDLES,
            exchange=Exchange.COINBASE,
            api_symbol="test",
            next_fetch_at=datetime(2099, 1, 1, tzinfo=UTC),
        )

        with patch("quant_tick.models.candles.Candle.candles") as mock_candles:
            response = aggregate_candle_data(
                [{"exchange": Exchange.COINBASE, "api_symbol": "test"}]
            )

        self.assertEqual(response, {"ok": True, "skipped": "backoff"})
        mock_candles.assert_not_called()

    def test_aggregate_skips_when_task_is_locked(self):
        Candle.objects.create(symbol=self.symbol)
        owner = uuid4()
        state = TaskState.objects.create(
            lock_token=owner,
            task_type=TaskType.AGGREGATE_CANDLES,
            exchange=Exchange.COINBASE,
            api_symbol="test",
            locked_until=datetime(2099, 1, 1, tzinfo=UTC),
        )

        with patch("quant_tick.models.candles.Candle.candles") as mock_candles:
            response = aggregate_candle_data(
                [{"exchange": Exchange.COINBASE, "api_symbol": "test"}]
            )

        self.assertEqual(response, {"ok": True, "skipped": "locked"})
        mock_candles.assert_not_called()
        state.refresh_from_db()
        self.assertEqual(state.lock_token, owner)

    def test_stale_worker_cannot_release_or_mark_successor_lease(self):
        Candle.objects.create(symbol=self.symbol)
        successor = {}

        def take_over_lease(_candle, *_args, **_kwargs):
            task_state = TaskState.objects.get(
                task_type=TaskType.AGGREGATE_CANDLES,
                exchange=Exchange.COINBASE,
                api_symbol="test",
            )
            TaskState.objects.filter(pk=task_state.pk).update(
                locked_until=datetime(2000, 1, 1, tzinfo=UTC),
            )
            new_owner = TaskState.objects.get(pk=task_state.pk)
            self.assertTrue(new_owner.acquire())
            successor["token"] = new_owner.lock_token
            successor["locked_until"] = new_owner.locked_until

        with (
            patch(
                "quant_tick.models.candles.Candle.candles",
                autospec=True,
                side_effect=take_over_lease,
            ),
            self.assertRaisesRegex(TaskLeaseLost, "ownership lost"),
        ):
            aggregate_candle_data([{}])

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_CANDLES,
            exchange=Exchange.COINBASE,
            api_symbol="test",
        )
        self.assertEqual(task_state.lock_token, successor["token"])
        self.assertEqual(
            task_state.locked_until,
            successor["locked_until"],
        )
        self.assertEqual(task_state.recent_error_count, 0)
        self.assertIsNone(task_state.recent_error_at)
        self.assertIsNone(task_state.next_fetch_at)

    def test_success_finalizer_rechecks_owner_inside_locked_transaction(self):
        Candle.objects.create(symbol=self.symbol)
        successor = {}

        def take_over_before_clear(*, state):
            TaskState.objects.filter(pk=state.pk).update(
                locked_until=datetime(2000, 1, 1, tzinfo=UTC),
            )
            new_owner = TaskState.objects.get(pk=state.pk)
            self.assertTrue(new_owner.acquire())
            successor["token"] = new_owner.lock_token
            successor["locked_until"] = new_owner.locked_until
            clear_task_recent_error(state=state)

        with (
            patch("quant_tick.models.candles.Candle.candles"),
            patch(
                "quant_tick.services.aggregate_candles.clear_task_recent_error",
                side_effect=take_over_before_clear,
            ),
            self.assertRaisesRegex(TaskLeaseLost, "ownership lost"),
        ):
            aggregate_candle_data([{}])

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_CANDLES,
            exchange=Exchange.COINBASE,
            api_symbol="test",
        )
        self.assertEqual(task_state.lock_token, successor["token"])
        self.assertEqual(task_state.locked_until, successor["locked_until"])
        self.assertEqual(task_state.recent_error_count, 0)
        self.assertIsNone(task_state.recent_error_at)
        self.assertIsNone(task_state.next_fetch_at)

    def test_second_conflict_defers_only_that_series_without_backoff(self):
        candles = [Candle.objects.create(symbol=self.symbol) for _ in range(2)]
        with (
            patch.object(
                Candle,
                "candles",
                autospec=True,
                side_effect=[AggregationConflict(), AggregationConflict(), None],
            ) as collect,
            self.assertLogs("quant_tick.services.aggregate_candles", level="WARNING"),
        ):
            response = aggregate_candle_data([{}])

        self.assertEqual(response, {"ok": True, "processed": 1, "deferred": 1})
        first, retry, other = collect.call_args_list
        self.assertEqual(first, retry)
        self.assertCountEqual([first.args[0], other.args[0]], candles)
        state = TaskState.objects.get(api_symbol=self.symbol.api_symbol)
        self.assertEqual(state.recent_error_count, 1)
        self.assertIsNone(state.next_fetch_at)
        self.assertIsNone(state.lock_token)
        with patch.object(Candle, "candles"):
            self.assertEqual(aggregate_candle_data([{}])["processed"], 2)
        state.refresh_from_db()
        self.assertEqual(state.recent_error_count, 0)

    def test_lost_lease_prevents_immediate_conflict_retry(self):
        Candle.objects.create(symbol=self.symbol)
        successor = uuid4()

        def lose_lease(*args, **kwargs):
            TaskState.objects.filter(api_symbol=self.symbol.api_symbol).update(
                lock_token=successor
            )
            raise AggregationConflict

        with (
            patch.object(Candle, "candles", side_effect=lose_lease) as collect,
            self.assertRaises(TaskLeaseLost),
        ):
            aggregate_candle_data([{}])

        collect.assert_called_once()
        state = TaskState.objects.get(api_symbol=self.symbol.api_symbol)
        self.assertEqual(state.lock_token, successor)
        self.assertEqual(state.recent_error_count, 0)

    def test_aggregate_marks_error_when_aggregation_fails(self):
        Candle.objects.create(symbol=self.symbol)
        Candle.objects.create(symbol=self.symbol)

        with (
            patch(
                "quant_tick.models.candles.Candle.candles",
                autospec=True,
                side_effect=[None, RuntimeError("boom")],
            ) as collect,
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            aggregate_candle_data([{}])

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_CANDLES,
            exchange=Exchange.COINBASE,
            api_symbol="test",
        )
        self.assertEqual(collect.call_count, 2)
        self.assertEqual(task_state.recent_error_count, 1)
        self.assertIsNotNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)

    def test_aggregate_marks_transient_task_error_without_backoff(self):
        Candle.objects.create(symbol=self.symbol)

        with (
            patch(
                "quant_tick.models.candles.Candle.candles",
                autospec=True,
                side_effect=OperationalError("server closed the connection"),
            ),
            self.assertRaises(OperationalError),
        ):
            aggregate_candle_data([{}])

        task_state = TaskState.objects.get(
            task_type=TaskType.AGGREGATE_CANDLES,
            exchange=Exchange.COINBASE,
            api_symbol="test",
        )
        self.assertEqual(task_state.recent_error_count, 1)
        self.assertIsNone(task_state.next_fetch_at)
        self.assertIsNone(task_state.locked_until)
