from collections.abc import Callable
from datetime import date, datetime

from quant_tick.constants import Frequency, TradeDataRetry
from quant_tick.controllers import (
    ChunkedExchangeS3,
    ExchangeWebSocket,
)
from quant_tick.controllers.s3 import ArchiveRetry, collect_archive_trades
from quant_tick.lib import gzip_chunk_downloader
from quant_tick.models import Symbol, TradeData
from quant_tick.services.trade_retries import DailyReplacement

from .base import (
    BybitMixin,
    BybitS3Mixin,
    BybitSpotS3Mixin,
    validate_bybit_trade_symbol,
)


def bybit_trades(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    on_data_frame: Callable,
    retry: TradeDataRetry = False,
    verbose: bool = False,
    *,
    staged: DailyReplacement | None = None,
    repairs: ArchiveRetry | None = None,
) -> None:
    """Validate WebSocket minutes before archives, then recover remaining minutes."""
    category = validate_bybit_trade_symbol(symbol)
    archive = BybitSpotTradesS3 if category == "spot" else BybitTradesS3
    collect_archive_trades(
        symbol,
        timestamp_from,
        timestamp_to,
        on_data_frame,
        archive=archive,
        followup=BybitTradesWebSocket,
        staged=staged,
        repairs=repairs,
        retry=retry,
        verbose=verbose,
    )


class BybitTradesS3(BybitS3Mixin, ChunkedExchangeS3):
    """Bybit trades S3."""

    archive_chunksize = 200_000
    allow_descending_archive = True

    def get_data_frame_chunks(self, value: date):
        """Download one complete archive and return its CSV chunks."""
        return gzip_chunk_downloader(
            self.get_url(value),
            self.gzipped_csv_columns,
            chunksize=self.archive_chunksize,
        )


class BybitSpotTradesS3(BybitSpotS3Mixin, ChunkedExchangeS3):
    """Bybit spot trades S3."""

    allow_descending_archive = True

    def get_data_frame_chunks(self, value: date):
        return gzip_chunk_downloader(
            self.get_url(value),
            self.gzipped_csv_columns,
            chunksize=self.archive_chunksize,
        )


class BybitTradesWebSocket(BybitMixin, ExchangeWebSocket):
    """Bybit trades WebSocket."""

    def validate_websocket_partition(
        self, row, timestamp_to, candles, *, validated_only=True
    ):
        # Retain validated history when retained WebSocket rows are incomplete.
        if TradeData.objects.filter(
            symbol=self.symbol,
            timestamp=row.timestamp,
            frequency=Frequency.MINUTE,
            ok=True,
        ).exists():
            return None
        return super().validate_websocket_partition(
            row, timestamp_to, candles, validated_only=validated_only
        )
