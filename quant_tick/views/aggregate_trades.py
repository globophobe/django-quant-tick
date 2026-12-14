import logging
from datetime import datetime

import httpx2
import pandas as pd
from django.db.models import QuerySet
from django.http import HttpRequest, JsonResponse
from django.views import View

from quant_tick.constants import RETRY_INDETERMINATE, TaskType
from quant_tick.exchanges import api
from quant_tick.exchanges.api import TRADE_SUPPORTED_EXCHANGES
from quant_tick.forms import (
    AggregateTradeRequestForm,
    TimeRangeRequestForm,
    format_form_errors,
)
from quant_tick.lib import get_current_time, get_min_time
from quant_tick.lib.download import ArchiveDownloadError
from quant_tick.lib.task_errors import is_transient_task_error
from quant_tick.models import Symbol, TaskState
from quant_tick.services.aggregate_candles import aggregate_candle_data
from quant_tick.services.task_lease import (
    TaskLease,
    TaskLeaseLost,
    clear_task_recent_error,
    mark_task_recent_error,
)

logger = logging.getLogger(__name__)

SOFT_COLLECTION_STATUS_CODES = {530}


def is_transient_collection_error(exc: Exception) -> bool:
    return isinstance(exc, httpx2.TransportError) or is_transient_task_error(exc)


def is_soft_collection_error(exc: Exception) -> bool:
    return (
        isinstance(exc, httpx2.HTTPStatusError)
        and exc.response.status_code in SOFT_COLLECTION_STATUS_CODES
    )


def get_timestamp_range(
    delta: pd.Timedelta,
    *,
    current_time: datetime | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    current_time = get_current_time() if current_time is None else current_time
    timestamp_to = get_min_time(current_time, "1min")
    timestamp_from = get_min_time(timestamp_to - delta, "1d")
    return timestamp_from, timestamp_to


def get_request_params(request: HttpRequest) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Parse aggregate request params."""
    form = TimeRangeRequestForm(request.GET)
    if not form.is_valid():
        raise ValueError(format_form_errors(form))
    return get_timestamp_range(form.cleaned_data["time_ago"])


class AggregateTradeDataView(View):
    queryset = Symbol.objects.filter(
        is_active=True,
        exchange__in=TRADE_SUPPORTED_EXCHANGES,
    )

    def get_query_form(self, request: HttpRequest) -> AggregateTradeRequestForm:
        data = request.GET.copy()
        data["exchange"] = self.kwargs.get("exchange")
        form = AggregateTradeRequestForm(data)
        if not form.is_valid():
            raise ValueError(format_form_errors(form))
        return form

    def get_queryset(self, params: dict) -> QuerySet:
        queryset = self.queryset.filter(exchange=params["exchange"])
        api_symbol = params["api_symbol"]
        if api_symbol:
            queryset = queryset.filter(api_symbol=api_symbol)
        return queryset

    def get_params(self, request: HttpRequest):
        form = self.get_query_form(request)
        start, end = get_timestamp_range(form.cleaned_data["time_ago"])
        markets = {}
        for symbol in self.get_queryset(form.cleaned_data):
            markets.setdefault(symbol.api_symbol, []).append(symbol)
        return markets.values(), start, end

    def get_recent_retry_window(
        self,
        timestamp_from,
        timestamp_to,
    ) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        retry_from = get_min_time(timestamp_to - pd.Timedelta("1h"), "1min")
        retry_from = max(timestamp_from, retry_from)
        if retry_from >= timestamp_to:
            return None
        return retry_from, timestamp_to

    def collect(self, symbol, start, end, lease: TaskLease) -> None:
        logger.info("%s: starting...", symbol)
        retry_window = self.get_recent_retry_window(start, end)
        if retry_window is not None:
            try:
                api(
                    symbol,
                    *retry_window,
                    RETRY_INDETERMINATE,
                    assert_lease_owned=lease.assert_owned,
                )
            except (httpx2.TransportError, TimeoutError, ArchiveDownloadError):
                logger.warning(
                    "%s: recent trade retry unavailable, continuing gap collection",
                    symbol,
                    exc_info=True,
                )
            lease.assert_owned()
        api(symbol, start, end, False, assert_lease_owned=lease.assert_owned)
        lease.assert_owned()

    def get(self, request: HttpRequest, *args, **kwargs) -> JsonResponse:
        try:
            markets, start, end = self.get_params(request)
        except ValueError as exc:
            return JsonResponse({"error": str(exc)}, status=400)

        aggregate_candle_params = []
        skipped = []
        for symbols in markets:
            # Configurations have separate storage but share a market lease.
            market = symbols[0]
            task_state = TaskState.for_symbol(TaskType.AGGREGATE_TRADES, market)
            with TaskLease(task_state) as lease:
                if lease.skipped:
                    skipped.append(lease.skipped)
                    continue
                try:
                    lease.start_heartbeat()
                    for symbol in symbols:
                        self.collect(symbol, start, end, lease)
                except TaskLeaseLost:
                    raise
                except ArchiveDownloadError:
                    lease.assert_owned()
                    raise
                except httpx2.HTTPStatusError as exc:
                    lease.assert_owned()
                    if is_soft_collection_error(exc):
                        logger.warning("%s: collection skipped: %s", market, exc)
                        continue
                    mark_task_recent_error(state=task_state)
                    raise
                except Exception as exc:
                    mark_task_recent_error(
                        state=task_state, backoff=not is_transient_collection_error(exc)
                    )
                    raise
                clear_task_recent_error(state=task_state)
                aggregate_candle_params.append(
                    {"exchange": market.exchange, "api_symbol": market.api_symbol}
                )

        if skipped and len(skipped) == len(markets):
            reason = "backoff" if "backoff" in skipped else "locked"
            return JsonResponse({"ok": True, "skipped": reason})
        if aggregate_candle_params:
            aggregate_candle_data(aggregate_candle_params)
        return JsonResponse({"ok": True})
