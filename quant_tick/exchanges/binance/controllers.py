import datetime
from collections.abc import Callable

from quant_tick.constants import TradeDataRetry
from quant_tick.controllers import ChunkedExchangeS3, ExchangeREST
from quant_tick.controllers.s3 import ArchiveRetry, collect_archive_trades
from quant_tick.lib import zip_chunk_downloader
from quant_tick.models import Symbol
from quant_tick.services.trade_retries import DailyReplacement

from .base import BinanceMixin, BinanceS3Mixin


def binance_trades(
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
    """Get Binance trades."""
    collect_archive_trades(
        symbol,
        timestamp_from,
        timestamp_to,
        on_data_frame,
        archive=BinanceTradesS3,
        followup=BinanceTradesREST,
        staged=staged,
        repairs=repairs,
        retry=retry,
        verbose=verbose,
    )


class BinanceTradesREST(BinanceMixin, ExchangeREST):
    """Binance trades via REST API."""


class BinanceTradesS3(BinanceS3Mixin, ChunkedExchangeS3):
    """Binance trades via S3 archive."""

    def get_data_frame_chunks(self, value: datetime.date):
        return zip_chunk_downloader(
            self.get_url(value),
            self.csv_columns,
            chunksize=self.archive_chunksize,
            usecols=self.archive_csv_columns,
        )
