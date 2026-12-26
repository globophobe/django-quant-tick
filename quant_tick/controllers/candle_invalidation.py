"""Roll back dependent candle history before a trade partition changes."""

from datetime import datetime, timedelta
from decimal import Decimal
from functools import cached_property
from typing import TYPE_CHECKING

from django.db.models import Sum
from django.db.models.fields.json import KeyTextTransform
from django.db.models.functions import Cast, Coalesce

from quant_tick.constants import MAX_CALLBACK_CANDLE_GAP
from quant_tick.lib import get_min_time, parse_datetime
from quant_tick.lib.candles import adaptive_warmup_bounds
from quant_tick.models.base import BigDecimalField
from quant_tick.models.trades import TradeData

if TYPE_CHECKING:
    from quant_tick.models.candles import Candle
    from quant_tick.models.symbols import Symbol


class CandleInvalidator:
    """One trade write, inside the caller's symbol lock and transaction."""

    def __init__(self, candle_model: type["Candle"], symbol: "Symbol"):
        self.model = candle_model
        self.symbol = symbol

    def run(self, changed_from: datetime, changed_until: datetime) -> None:
        candidates = self.model.get_repair_candidates(self.symbol, changed_from)
        history = _AdaptiveRepairHistory(self.symbol)
        affected_ids = [
            series.pk
            for series in candidates
            if self._needs_rollback(series, changed_until, history)
        ]
        # Load concrete candle types only for series that need to roll back.
        for candle in self.model.objects.filter(pk__in=affected_ids).select_related(
            "symbol"
        ):
            self._rollback(candle, changed_from, changed_until)

    def _needs_rollback(self, series, changed_until, history):
        config = series.json_data
        days = config.get("moving_average_number_of_days", 0)
        history_from = self.model.checkpoint_history_from(
            series.history_from, series.first_timestamp, config
        )
        start = max(
            parse_datetime(value)
            for value in (series.date_from, self.symbol.date_from, history_from)
            if value is not None
        )
        if days:
            start, _ = adaptive_warmup_bounds(start, config)

        if changed_until > start:
            return True
        return bool(days) and history.enables_skipped_day(
            start, series.first_timestamp, days, config["sample_type"]
        )

    @staticmethod
    def _rollback(candle: "Candle", changed_from: datetime, changed_until: datetime):
        candle.lock_for_update()
        first = candle.get_first_checkpoint()
        if first is None:
            return
        first_timestamp, requested_from = first
        history_from = candle.clamp_history_from(requested_from)
        changed_from = max(changed_from, history_from)
        previous = candle.get_retry_cache(changed_from, changed_from)
        if previous:
            restart = previous.timestamp + timedelta(minutes=previous.frequency)
            data = previous.json_data
        else:
            # A compacted first checkpoint may extend past the correction.
            # Keep the original phase even when its totals cannot be reused.
            restart = max(history_from, min(changed_from, first_timestamp))
            data = candle.get_initial_cache(restart)

        restart, data = candle.get_repair_state(changed_from, restart, data)
        data["history_from"] = history_from
        candle.delete_dependent_data(restart, changed_until, data)
        candle.write_restart(restart, data)


class _AdaptiveRepairHistory:
    """Reuse trade-history reads across the adaptive series affected by one write."""

    def __init__(self, symbol):
        self.symbol = symbol
        self._prefixes = {}
        self._activity = {}

    @cached_property
    def first_trade(self):
        return (
            TradeData.objects.filter(symbol=self.symbol)
            .order_by("timestamp")
            .values_list("timestamp", flat=True)
            .first()
        )

    def connected_start(self, lower, upper):
        key = lower, upper
        if key not in self._prefixes:
            self._prefixes[key] = TradeData.objects.connected_start(
                self.symbol, lower, upper, max_gap=MAX_CALLBACK_CANDLE_GAP
            )
        return self._prefixes[key]

    def enables_skipped_day(self, start, first_checkpoint, days, sample_type):
        first_trade = self.first_trade
        if first_trade is None or first_trade <= start:
            return False
        # Earlier history can make the leading gap on the first trade's day tolerable.
        lower = get_min_time(first_trade, "1d")
        upper = lower + timedelta(days=days)
        if (
            first_trade == lower
            or first_trade - lower > MAX_CALLBACK_CANDLE_GAP
            or upper >= first_checkpoint
            or self.connected_start(lower, upper) - lower > MAX_CALLBACK_CANDLE_GAP
        ):
            return False
        key = lower, upper, sample_type
        if key not in self._activity:
            activity = Cast(
                KeyTextTransform.from_lookup(f"json_data__candle__{sample_type}"),
                BigDecimalField("total"),
            )
            if sample_type == "ticks":
                activity -= Coalesce(
                    Cast(
                        KeyTextTransform("zero_ticks", "json_data"),
                        BigDecimalField("zero_ticks"),
                    ),
                    Decimal(0),
                )
            totals = TradeData.objects.filter(
                symbol=self.symbol, timestamp__gte=lower, timestamp__lt=upper
            ).aggregate(total=Sum(activity))
            self._activity[key] = totals["total"] or Decimal(0)
        return self._activity[key] > 0
