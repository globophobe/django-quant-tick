"""Trade representations for a single collection window."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, NamedTuple

from pandas import DataFrame

from .aggregate import (
    aggregate_trades,
    filter_by_timestamp,
    volume_filter_with_time_window,
)
from .dataframe import validate_totals

if TYPE_CHECKING:
    from quant_tick.models import Symbol


class TradePartition(NamedTuple):
    """A missing frame can be derived. An empty frame is an explicit input."""

    raw: DataFrame | None = None
    aggregated: DataFrame | None = None
    filtered: DataFrame | None = None

    @property
    def has_frames(self) -> bool:
        return any(frame is not None for frame in self)

    def require_frames(self) -> None:
        if not self.has_frames:
            raise ValueError(
                "Either raw_trades, aggregated_trades, or filtered_trades is required."
            )

    def prepare(self, symbol: Symbol, start: datetime, end: datetime) -> TradePartition:
        """Clip before deriving missing representations so each window stands alone."""

        def in_window(frame):
            return filter_by_timestamp(frame, start, end) if frame is not None else None

        raw = in_window(self.raw)
        aggregated = in_window(self.aggregated)
        filtered = in_window(self.filtered)
        threshold = symbol.significant_trade_filter
        has_raw = raw is not None and len(raw) > 0
        # Repaired raw files have no per-trade IDs. If the filtered frame
        # is already supplied, it needs no intermediate aggregation.
        need_filtered = threshold and filtered is None
        if aggregated is None and has_raw and (symbol.save_aggregated or need_filtered):
            aggregated = aggregate_trades(raw)
        if need_filtered and aggregated is not None and len(aggregated):
            filtered = volume_filter_with_time_window(aggregated, min_volume=threshold)

        prepared = TradePartition(raw, aggregated, filtered)
        validate_totals(**prepared.as_kwargs())
        return prepared

    @property
    def validation_frame(self) -> DataFrame:
        """Use the most processed representation available, even when empty."""
        if self.filtered is not None:
            return self.filtered
        if self.aggregated is not None:
            return self.aggregated
        return self.raw if self.raw is not None else DataFrame()

    @property
    def uid(self) -> str:
        """Keep the first source ID before aggregation or filtering changes it."""
        uid = ""
        for frame in self:
            if frame is not None and len(frame) and not uid:
                uid = frame.iloc[0].uid
        return uid

    def enabled_for(self, symbol: Symbol) -> TradePartition:
        return TradePartition(
            raw=self.raw if symbol.save_raw else None,
            aggregated=self.aggregated if symbol.save_aggregated else None,
            filtered=self.filtered if symbol.significant_trade_filter else None,
        )

    def as_kwargs(self) -> dict[str, DataFrame]:
        frames = {
            "raw_trades": self.raw,
            "aggregated_trades": self.aggregated,
            "filtered_trades": self.filtered,
        }
        return {key: frame for key, frame in frames.items() if frame is not None}
