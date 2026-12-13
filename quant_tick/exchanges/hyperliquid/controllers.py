from collections.abc import Callable
from datetime import datetime

from pandas import DataFrame

from quant_tick.constants import Frequency, TradeDataRetry
from quant_tick.controllers import ExchangeWebSocket
from quant_tick.controllers.repair import ExchangeRepair
from quant_tick.lib import iter_missing
from quant_tick.models import Symbol, TradeData

from ..quicknode.api import available, history_start
from ..quicknode.candles import validation_candles
from ..quicknode.trades import QuickNodeTrades
from .candles import (
    fill_quicknode_candles,
    hyperliquid_candles,
    native_hyperliquid_candles,
)


def hyperliquid_trades(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    on_data_frame: Callable,
    retry: TradeDataRetry = False,
    verbose: bool = False,
) -> None:
    """Keep native spot/perpetual trades; backfill gaps with optional QuickNode."""
    controller = HyperliquidTradesWebSocket
    if available():
        controller = HyperliquidTrades
    controller(
        symbol,
        timestamp_from=timestamp_from,
        timestamp_to=timestamp_to,
        on_data_frame=on_data_frame,
        retry=retry,
        verbose=verbose,
    ).main()


class HyperliquidTradesWebSocket(ExchangeWebSocket):
    """Hyperliquid trades WebSocket."""

    def get_candles(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
    ) -> DataFrame:
        return hyperliquid_candles(
            self.symbol.api_symbol,
            timestamp_from,
            timestamp_to,
            resolution="1m",
            allow_quicknode=False,
        )

    def validate_websocket_partition(
        self, row, timestamp_to, candles, *, validated_only=True
    ):
        # Removing a vendor key must not downgrade previously validated history.
        if TradeData.objects.filter(
            symbol=self.symbol,
            timestamp=row.timestamp,
            frequency=Frequency.MINUTE,
            ok=True,
        ).exists():
            return None
        partition = super().validate_websocket_partition(
            row, timestamp_to, candles, validated_only=validated_only
        )
        if validated_only and partition is not None:
            # Count enabled frames after deriving aggregates and filters. A
            # valid aggregate alone cannot supply a requested raw file.
            supplied = sum(frame is not None and not frame.empty for frame in partition)
            if supplied != len(self.symbol.trade_data_fields):
                return None
        return partition


class HyperliquidTrades(QuickNodeTrades, ExchangeRepair, HyperliquidTradesWebSocket):
    """Keep native minutes and use QuickNode for missing trades and older candles."""

    def history_start(self):
        return history_start()

    def retry_partitions(self, start, end, candles):
        """Reuse validated native minutes before requesting any vendor fills."""
        native = self.validate_websocket_partitions(start, end, candles)
        partitions = list(native.values())
        for lower, upper in iter_missing(start, end, native):
            first = self.history_start() if available() else None
            if first is None or lower < first.ceil("min"):
                return None
            partitions.extend(super().retry_partitions(lower, upper, candles))
        return partitions

    def get_native_candles(self, timestamp_from, timestamp_to):
        return native_hyperliquid_candles(
            self.symbol.api_symbol, timestamp_from, timestamp_to
        )

    def get_validation_candles(self, timestamp_from, timestamp_to, native):
        return fill_quicknode_candles(
            self.symbol.api_symbol,
            timestamp_from,
            timestamp_to,
            native,
            resolution="1m",
            fetch=validation_candles,
        )
