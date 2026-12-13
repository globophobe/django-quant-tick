from collections.abc import Callable
from datetime import datetime

from quant_tick.constants import TradeDataRetry
from quant_tick.controllers import ExchangeREST
from quant_tick.models import Symbol

from .base import BitfinexMixin
from .trades import get_trades


def bitfinex_trades(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    on_data_frame: Callable,
    retry: TradeDataRetry = False,
    verbose: bool = False,
) -> None:
    """Get Bitfinex trades."""
    BitfinexTrades(
        symbol,
        timestamp_from=timestamp_from,
        timestamp_to=timestamp_to,
        on_data_frame=on_data_frame,
        retry=retry,
        verbose=verbose,
    ).main()


class BitfinexTrades(BitfinexMixin, ExchangeREST):
    """Bitfinex trades."""


class BitfinexTradeWindow(BitfinexTrades):
    """Read one isolated repair range without buffering older minutes."""

    def get_pagination_id(self, timestamp_to):
        # The venue includes both endpoints.
        return super().get_pagination_id(timestamp_to) - 1

    def iter_api(self, timestamp_from, pagination_id):
        return get_trades(
            self.symbol.api_symbol, timestamp_from, pagination_id, bounded=True
        )
