from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

from django.db import models
from pandas import DataFrame

from quant_tick.constants import TradeDataRetry

if TYPE_CHECKING:
    from quant_tick.models.trades import TradeData


class BaseController:
    """Collect one symbol over a requested range, one slice at a time."""

    def __init__(
        self,
        symbol: models.Model,
        timestamp_from: datetime,
        timestamp_to: datetime,
        on_data_frame: Callable,
        retry: TradeDataRetry = False,
        verbose: bool = True,
        *,
        staged: dict[datetime, "TradeData"] | None = None,
    ) -> None:
        self.symbol = symbol
        self.timestamp_from = timestamp_from
        self.timestamp_to = timestamp_to
        self.on_data_frame = on_data_frame
        self.retry = retry
        self.verbose = verbose
        self.staged = staged

    @property
    def log_format(self) -> str:
        symbol = str(self.symbol)
        return f"{symbol}: {{timestamp}}"

    @property
    def columns(self) -> list:
        """Canonical trade-data column order."""
        return [
            "uid",
            "timestamp",
            "nanoseconds",
            "price",
            "volume",
            "notional",
            "tickRule",
            "index",
        ]

    def main(self) -> None:
        """Fetch data and pass normalized frames to on_data_frame."""
        raise NotImplementedError

    def get_candles(
        self, timestamp_from: datetime, timestamp_to: datetime
    ) -> DataFrame:
        """Fetch exchange candle data for validation."""
        raise NotImplementedError
