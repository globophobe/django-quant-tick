import logging
from datetime import UTC, datetime

from django.db.models import QuerySet

from quant_tick.constants import MAX_CALLBACK_CANDLE_GAP, TaskType
from quant_tick.lib import get_current_time, get_min_time
from quant_tick.lib.task_errors import is_transient_task_error
from quant_tick.models import Candle, TaskState
from quant_tick.services.task_lease import (
    TaskLease,
    TaskLeaseLost,
    clear_task_recent_error,
    mark_task_recent_error,
)

logger = logging.getLogger(__name__)

DEFAULT_TIMESTAMP_FROM = datetime(2009, 1, 3, tzinfo=UTC)


class AggregateCandleService:
    """Aggregate callbacks across gaps up to one hour with per-symbol leases."""

    def get_queryset(self, payload: dict) -> QuerySet:
        queryset = Candle.objects.filter(is_active=True).select_related("symbol")
        exchange = payload.get("exchange") or ""
        if exchange:
            queryset = queryset.filter(symbol__exchange=exchange)
        api_symbol = payload.get("api_symbol")
        if api_symbol:
            queryset = queryset.filter(symbol__api_symbol=api_symbol)
        return queryset

    def get_request_params(self, payload: dict) -> tuple[datetime, datetime, bool]:
        timestamp_to = get_min_time(get_current_time(), "1min")
        if payload.get("timestamp_from"):
            timestamp_from = get_min_time(payload["timestamp_from"], "1h")
            retry = True
        elif payload.get("time_ago"):
            timestamp_from = get_min_time(timestamp_to - payload["time_ago"], "1d")
            retry = False
        else:
            timestamp_from = DEFAULT_TIMESTAMP_FROM
            retry = False
        return timestamp_from, timestamp_to, retry

    def get_tasks(self, payloads: list[dict]):
        """Run all configurations under the market's first matching payload and lease."""
        tasks = {}
        for payload in payloads:
            params = self.get_request_params(payload)
            groups = {}
            for candle in self.get_queryset(payload):
                key = candle.symbol.exchange, candle.symbol.api_symbol
                groups.setdefault(key, []).append(candle)
            for key, candles in groups.items():
                tasks.setdefault(key, (candles[0].symbol, candles, params))
        return tasks.values()

    def collect(self, candles: list[Candle], params: tuple, lease: TaskLease) -> None:
        for candle in candles:
            logger.info("%s: starting...", candle)
            candle.candles(
                *params,
                assert_lease_owned=lease.assert_owned,
                max_gap=MAX_CALLBACK_CANDLE_GAP,
            )
            lease.assert_owned()

    def aggregate(self, payloads: list[dict]) -> dict:
        processed = 0
        skipped = set()
        for symbol, candles, params in self.get_tasks(payloads):
            task_state = TaskState.for_symbol(TaskType.AGGREGATE_CANDLES, symbol)
            with TaskLease(task_state) as lease:
                if lease.skipped:
                    skipped.add(lease.skipped)
                    continue
                try:
                    lease.start_heartbeat()
                    self.collect(candles, params, lease)
                except TaskLeaseLost:
                    raise
                except Exception as exc:
                    mark_task_recent_error(
                        state=task_state, backoff=not is_transient_task_error(exc)
                    )
                    raise
                clear_task_recent_error(state=task_state)
                processed += len(candles)

        if skipped and not processed:
            return {
                "ok": True,
                "skipped": "backoff" if "backoff" in skipped else "locked",
            }
        return {"ok": True, "processed": processed}


def aggregate_candle_data(payloads: list[dict]) -> dict:
    return AggregateCandleService().aggregate(payloads)
