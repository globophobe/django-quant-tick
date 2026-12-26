import logging

from django.db.models import Q
from django.http import HttpRequest, JsonResponse
from django.views import View

from quant_tick.constants import Exchange, SymbolType, TaskType
from quant_tick.exchanges.api import (
    EXCHANGE_CANDLE_SUPPORTED_EXCHANGES,
    FUNDING_SUPPORTED_EXCHANGES,
)
from quant_tick.exchanges.api import (
    exchange_candles as fetch_symbol_exchange_candles,
)
from quant_tick.exchanges.api import (
    funding as fetch_symbol_funding,
)
from quant_tick.exchanges.perpetual_stats import (
    enabled_perpetual_stats_exchanges,
)
from quant_tick.exchanges.perpetual_stats import (
    perpetual_stats as fetch_symbol_perpetual_stats,
)
from quant_tick.exchanges.phoenix.snapshots import collect_snapshot
from quant_tick.forms import (
    FetchExchangeDataRequestForm,
    format_form_errors,
)
from quant_tick.lib import get_current_time
from quant_tick.models import Symbol, TaskState
from quant_tick.services.task_lease import (
    TaskLease,
    TaskLeaseLost,
    clear_task_recent_error,
    mark_task_recent_error,
)
from quant_tick.views.aggregate_trades import (
    get_timestamp_range,
    is_soft_collection_error,
    is_transient_collection_error,
)

logger = logging.getLogger(__name__)


class FetchExchangeDataView(View):
    queryset = Symbol.objects.filter(
        ~Q(exchange_candle_resolution="")
        | Q(
            exchange__in=FUNDING_SUPPORTED_EXCHANGES,
            symbol_type=SymbolType.PERPETUAL,
        ),
        is_active=True,
        exchange__in=(
            EXCHANGE_CANDLE_SUPPORTED_EXCHANGES | FUNDING_SUPPORTED_EXCHANGES
        ),
    )

    def get_query_form(self, request: HttpRequest) -> FetchExchangeDataRequestForm:
        form = FetchExchangeDataRequestForm(request.GET)
        if not form.is_valid():
            raise ValueError(format_form_errors(form))
        return form

    def get_exchanges(self, exchange: str) -> tuple[str, ...]:
        if not exchange:
            return tuple(
                self.queryset.order_by("exchange")
                .values_list("exchange", flat=True)
                .distinct()
            )
        if not self.queryset.filter(exchange=exchange).exists():
            raise ValueError("Exchange data is not configured for this exchange.")
        return (exchange,)

    def get_symbols(self, exchange: str, api_symbol: str) -> list[Symbol]:
        queryset = self.queryset.filter(exchange=exchange)
        if api_symbol:
            queryset = queryset.filter(api_symbol=api_symbol)
        return list(queryset)

    def fetch_symbol_exchange_data(
        self,
        symbol: Symbol,
        timestamp_from,
        timestamp_to,
        retry: bool,
        *,
        current_timestamp_to,
        lease: TaskLease,
    ) -> str:
        task = lease.state.task_type
        if task == TaskType.FETCH_PERPETUAL_STATS:
            logger.info(f"{symbol!s}: perpetual stats data starting...")
            if symbol.exchange == Exchange.PHOENIX:
                collect_snapshot(symbol, assert_lease_owned=lease.assert_owned)
            fetch_symbol_perpetual_stats(
                symbol,
                timestamp_from,
                current_timestamp_to,
                retry,
                assert_lease_owned=lease.assert_owned,
            )
            return "perpetual_stats"

        if task == TaskType.FETCH_FUNDING:
            logger.info(f"{symbol!s}: funding starting...")
            fetch_symbol_funding(
                symbol,
                timestamp_from,
                current_timestamp_to,
                retry,
                assert_lease_owned=lease.assert_owned,
            )
            return "funding"
        if task == TaskType.FETCH_EXCHANGE_CANDLES:
            logger.info(f"{symbol!s}: exchange candles starting...")
            fetch_symbol_exchange_candles(
                symbol,
                timestamp_from,
                timestamp_to,
                resolution=symbol.exchange_candle_resolution,
                retry=retry,
                assert_lease_owned=lease.assert_owned,
            )
            return "exchange_candles"
        raise ValueError(f"Unexpected exchange data task: {task}")

    def fetch_with_lease(
        self, lease: TaskLease, symbol: Symbol, start, end, retry, current_timestamp_to
    ) -> str:
        if lease.skipped:
            return "skipped"
        try:
            lease.start_heartbeat()
            result = self.fetch_symbol_exchange_data(
                symbol,
                start,
                end,
                retry,
                current_timestamp_to=current_timestamp_to,
                lease=lease,
            )
        except TaskLeaseLost:
            raise
        except Exception as exc:
            if is_soft_collection_error(exc):
                lease.assert_owned()
                logger.warning("%s: %s skipped: %s", symbol, lease.state.task_type, exc)
            else:
                mark_task_recent_error(
                    state=lease.state, backoff=not is_transient_collection_error(exc)
                )
                logger.exception("%s: %s failed", symbol, lease.state.task_type)
            return "failed"
        clear_task_recent_error(state=lease.state)
        return result

    def fetch_exchange_data(
        self,
        exchange: str,
        timestamp_from,
        timestamp_to,
        retry: bool,
        api_symbol: str,
        *,
        current_timestamp_to,
    ) -> dict:
        """Collect funding and candles under independent leases and backoffs.

        Count each task separately. Run optional statistics only after all
        configured native tasks for the symbol succeed on this pass.
        """
        counts = {
            "funding": 0,
            "perpetual_stats": 0,
            "exchange_candles": 0,
            "failed": 0,
            "skipped": 0,
        }
        stats_enabled = exchange in enabled_perpetual_stats_exchanges()
        for symbol in self.get_symbols(exchange, api_symbol):
            perpetual = symbol.symbol_type == SymbolType.PERPETUAL
            tasks = []
            if perpetual and exchange in FUNDING_SUPPORTED_EXCHANGES:
                tasks.append(TaskType.FETCH_FUNDING)
            if symbol.exchange_candle_resolution:
                tasks.append(TaskType.FETCH_EXCHANGE_CANDLES)
            if perpetual and stats_enabled:
                tasks.append(TaskType.FETCH_PERPETUAL_STATS)
            native_ready = True
            for task in tasks:
                if task == TaskType.FETCH_PERPETUAL_STATS and not native_ready:
                    break
                with TaskLease(TaskState.for_symbol(task, symbol)) as lease:
                    try:
                        result = self.fetch_with_lease(
                            lease,
                            symbol,
                            timestamp_from,
                            timestamp_to,
                            retry,
                            current_timestamp_to,
                        )
                    except TaskLeaseLost:
                        logger.exception("%s: %s lease ownership lost", symbol, task)
                        result = "failed"
                counts[result] += 1
                if result in ("failed", "skipped"):
                    native_ready = False
        return counts

    def fetch_exchange_data_for_exchanges(
        self,
        exchanges: tuple[str, ...],
        timestamp_from,
        timestamp_to,
        retry: bool,
        api_symbol: str,
        *,
        current_timestamp_to,
    ) -> dict:
        data = {}
        totals = {
            "funding": 0,
            "perpetual_stats": 0,
            "exchange_candles": 0,
            "failed": 0,
            "skipped": 0,
        }
        for exchange in exchanges:
            counts = self.fetch_exchange_data(
                exchange,
                timestamp_from,
                timestamp_to,
                retry,
                api_symbol,
                current_timestamp_to=current_timestamp_to,
            )
            data[exchange] = counts
            totals["funding"] += counts["funding"]
            totals["perpetual_stats"] += counts["perpetual_stats"]
            totals["exchange_candles"] += counts["exchange_candles"]
            totals["failed"] += counts["failed"]
            totals["skipped"] += counts["skipped"]
        return {**totals, "exchanges": data}

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            form = self.get_query_form(request)
            query = form.cleaned_data
            exchanges = self.get_exchanges(query["exchange"])
            current_time = get_current_time()
            timestamp_from, timestamp_to = get_timestamp_range(
                query["time_ago"],
                current_time=current_time,
            )
        except ValueError as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        counts = self.fetch_exchange_data_for_exchanges(
            exchanges,
            timestamp_from,
            timestamp_to,
            False,
            query["api_symbol"],
            current_timestamp_to=current_time,
        )
        return JsonResponse({"ok": counts["failed"] == 0, **counts})
