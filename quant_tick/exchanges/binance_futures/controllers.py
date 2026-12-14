import datetime
from collections.abc import Callable
from functools import wraps

from pandas import DataFrame

from quant_tick.constants import TradeDataRetry
from quant_tick.controllers import ChunkedExchangeS3, ExchangeREST
from quant_tick.controllers.s3 import ArchiveRetry, collect_archive_trades
from quant_tick.exchanges.binance.api import BinanceTradeHistoryExhausted
from quant_tick.lib import zip_chunk_downloader
from quant_tick.lib.trade_partition import TradePartition
from quant_tick.models import Symbol
from quant_tick.services.trade_retries import DailyReplacement

from .base import BinanceFuturesMixin, BinanceFuturesS3Mixin


def _store_as_aggregated(on_data_frame: Callable) -> Callable:
    @wraps(on_data_frame)
    def callback(
        symbol: Symbol,
        timestamp_from: datetime.datetime,
        timestamp_to: datetime.datetime,
        data_frame: DataFrame,
        candles: DataFrame,
        **kwargs,
    ):
        if not kwargs:
            kwargs["aggregated_trades"] = data_frame
        return on_data_frame(
            symbol,
            timestamp_from,
            timestamp_to,
            data_frame,
            candles,
            **kwargs,
        )

    return callback


def binance_futures_trades(
    symbol: Symbol,
    timestamp_from: datetime.datetime,
    timestamp_to: datetime.datetime,
    on_data_frame: Callable,
    retry: TradeDataRetry = False,
    verbose: bool = False,
    *,
    staged: DailyReplacement | None = None,
    repairs: ArchiveRetry | None = None,
) -> None:
    """Get Binance Futures trades."""
    collect_archive_trades(
        symbol,
        timestamp_from,
        timestamp_to,
        _store_as_aggregated(on_data_frame),
        archive=BinanceFuturesTradesS3,
        followup=BinanceFuturesTradesREST,
        staged=staged,
        repairs=repairs,
        retry=retry,
        verbose=verbose,
    )


class BinanceFuturesTradesREST(BinanceFuturesMixin, ExchangeREST):
    """Walk backward until Binance rejects a query beyond retained REST history.

    The venue response, not a fixed age cutoff, ends collection. An unfinished
    partition is never persisted as empty or complete, including during retries.
    """

    def _rest_partition(self, start, end) -> TradePartition:
        # Spliced windows are prepared before the final callback. A second
        # aggregation here would count aggregate rows instead of fills.
        return TradePartition(aggregated=self.fetch_rest_data_frame(start, end))

    def main(self, *, websocket_rows=None) -> None:
        try:
            super().main(websocket_rows=websocket_rows)
        except BinanceTradeHistoryExhausted:
            return

    def retry_minutes(self, minutes, candles):
        try:
            return super().retry_minutes(minutes, candles)
        except BinanceTradeHistoryExhausted:
            return None


class BinanceFuturesTradesS3(BinanceFuturesS3Mixin, ChunkedExchangeS3):
    """Binance Futures trades S3."""

    def get_data_frame_chunks(self, value: datetime.date):
        return zip_chunk_downloader(
            self.get_url(value),
            self.csv_columns,
            chunksize=self.archive_chunksize,
        )
