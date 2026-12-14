"""Compare saved trade observations and summaries before replacing partitions."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

import pandas as pd

from quant_tick.constants import FileData, Frequency
from quant_tick.lib import (
    aggregate_candle,
    get_existing,
    get_min_time,
    has_timestamps,
    is_decimal_close,
)

if TYPE_CHECKING:
    from quant_tick.models import TradeData


def source_snapshot(rows):
    """Compare immutable file names and metadata without opening any files.

    An unused FileField can be None on a new instance and "" after reload.
    """
    return {
        row.pk: (
            row.timestamp,
            row.frequency,
            row.uid,
            row.raw_data.name or "",
            row.aggregated_data.name or "",
            row.filtered_data.name or "",
            row.json_data,
            row.ok,
        )
        for row in rows
    }


class TradeWritePlan:
    """Track the only rows a collection may replace, before any venue requests.

    Ordinary collection starts with gaps only. Retries include eligible rows
    from the planner's existing query. Index minutes by hour so looking up a
    callback never scans the full lookback or reads a trade file.
    """

    def __init__(self, symbol):
        self.symbol = symbol
        self._days = {}
        self._hours = {}

    def include(self, row: TradeData):
        if row.frequency == Frequency.DAY:
            self._days[row.timestamp.date()] = row
        else:
            hour = row.timestamp.replace(minute=0)
            self._hours.setdefault(hour, {})[row.pk] = row

    def originals(self, start, end) -> list[TradeData]:
        """Collector windows are bounded by the UTC hour."""
        day = self._days.get(start.date())
        rows = self._hours.get(start.replace(minute=0), {})
        return ([day] if day else []) + [
            row
            for row in rows.values()
            if row.timestamp < end
            and row.timestamp + timedelta(minutes=row.frequency) > start
        ]

    def written(self, row: TradeData, originals: list[TradeData]):
        for old in originals:
            if old.frequency == Frequency.DAY:
                self._days.pop(old.timestamp.date())
            else:
                self._hours[old.timestamp.replace(minute=0)].pop(old.pk)
        # A retained WebSocket minute can improve this call's own preliminary
        # archive write. Never grant that permission to another writer's row.
        if row.frequency == Frequency.MINUTE and row.ok is not True:
            self.include(row)


def validate_compaction_frames(partitions, field, frames):
    """Check totals for every representation and OHLC for the summary's source."""
    for row in partitions:
        payload = (row.json_data or {}).get("candle")
        if row not in frames:
            if (
                row.ok is not True
                or payload is not None
                or any(getattr(row, name).name for name in FileData)
            ):
                raise ValueError("Incomplete compaction file coverage.")
            continue

        summary = _frame_candle(frames[row], row)
        totals = _coverage_totals(summary or None)
        if (payload is not None or row.ok is True) and not _matching_totals(
            totals, _coverage_totals(payload)
        ):
            raise ValueError("Compaction file differs from saved totals.")
        if (
            payload is not None
            and field == row.get_candle_source_data()
            and not _matching_candle_metrics(summary, payload)
        ):
            raise ValueError("Compaction file differs from its saved summary.")


def _coverage_totals(candle: dict | None) -> dict[str, Decimal]:
    fields = ("volume", "notional", "ticks")
    totals = (
        {key: Decimal(str(candle[key])) for key in fields}
        if candle is not None
        else dict.fromkeys(fields, Decimal(0))
    )
    if any(not value.is_finite() for value in totals.values()):
        raise ValueError("Invalid trade coverage totals.")
    return totals


def _matching_totals(actual, expected, *, require_equal=True):
    # Signed quantities are not monotonic: a larger total cannot prove coverage.
    return all(
        (not require_equal and 0 <= value <= actual[key])
        or is_decimal_close(actual[key], value)
        for key, value in expected.items()
    )


def _frame_candle(frame, partition):
    if len(frame):
        end = partition.timestamp + pd.Timedelta(minutes=partition.frequency)
        if (
            frame.timestamp.isna().any()
            or not (
                (frame.timestamp >= partition.timestamp) & (frame.timestamp < end)
            ).all()
        ):
            raise ValueError("Trade file timestamps exceed its partition.")
    return (
        aggregate_candle(frame, min_volume_exponent=1, min_notional_exponent=1)
        if len(frame)
        else {}
    )


def _matching_candle_metrics(
    actual,
    expected,
    *,
    require_equal=True,
    match_open=False,
    match_close=False,
):
    """Compare observations and both sides of each recorded buy/total metric."""
    actual, expected = dict(actual), dict(expected)
    for metrics in (actual, expected):
        for key in list(metrics):
            if key.startswith("buy"):
                total_key = key[3].lower() + key[4:]
            elif "Buy" in key:
                total_key = key.replace("Buy", "")
            else:
                continue
            if total_key in metrics:
                metrics["sell_" + total_key] = Decimal(
                    str(metrics[total_key])
                ) - Decimal(str(metrics[key]))
    for key in expected:
        if key not in actual:
            return False
        if key == "timestamp":
            value, observed = pd.Timestamp(actual[key]), pd.Timestamp(expected[key])
            if pd.isna(value) or pd.isna(observed):
                return False
            if value != observed and (require_equal or match_open or value > observed):
                return False
            continue
        if actual[key] == expected[key]:
            continue
        if actual[key] is None or expected[key] is None:
            return False
        value, observed = Decimal(str(actual[key])), Decimal(str(expected[key]))
        if value == observed:
            continue
        if (
            require_equal
            or (key == "open" and match_open)
            or (key == "close" and match_close)
        ):
            return False
        count = (
            "sell_ticks"
            if key.startswith("sell_")
            else "buyTicks"
            if key.startswith("buy") or "Buy" in key
            else None
        )
        if (
            count in expected
            and count in actual
            and Decimal(str(actual[count])) == Decimal(str(expected[count]))
        ):
            # All trades on this side are present; extra opposite-side trades
            # cannot explain a different side quantity.
            return False
        if key == "high" and value < observed or key == "low" and value > observed:
            return False
        if key not in {"open", "high", "low", "close"} and not 0 <= observed <= value:
            return False
    return True


def _matching_summary_coverage(covering, rows):
    totals = _coverage_totals(None)
    candle = (covering.json_data or {}).get("candle") or {}
    reported = _coverage_totals(candle or None)
    covered_minutes = get_existing(
        {"timestamp": row.timestamp, "frequency": row.frequency} for row in rows
    )
    covers_full_window = has_timestamps(
        covering.timestamp,
        covering.timestamp + pd.Timedelta(minutes=covering.frequency),
        covered_minutes,
    )
    has_negative_quantity = False
    for row in rows:
        if "timestamp" in candle and row.timestamp <= pd.Timestamp(
            candle["timestamp"]
        ) < row.timestamp + pd.Timedelta(minutes=row.frequency):
            observed = (row.json_data or {}).get("candle")
            if (
                not observed
                or "timestamp" in observed
                and pd.Timestamp(observed["timestamp"])
                != pd.Timestamp(candle["timestamp"])
            ):
                return False
        for key, value in _coverage_totals((row.json_data or {}).get("candle")).items():
            totals[key] += value
            has_negative_quantity |= value < 0
    # Even with missing minutes, equal counts leave no trades to explain a difference.
    require_matching_totals = (
        covers_full_window
        or has_negative_quantity
        or reported["ticks"] == totals["ticks"]
    )
    if not _matching_totals(reported, totals, require_equal=require_matching_totals):
        return False
    populated = [row for row in rows if (row.json_data or {}).get("candle") is not None]
    candles = [row.json_data["candle"] for row in populated]
    metrics = {}
    if candles:
        if "timestamp" in candles[0]:
            metrics["timestamp"] = candles[0]["timestamp"]
        for key, item in (("open", candles[0]), ("close", candles[-1])):
            if key in item:
                metrics[key] = item[key]
        for key, aggregate in (("high", max), ("low", min)):
            values = [Decimal(str(item[key])) for item in candles if key in item]
            if values:
                metrics[key] = aggregate(values)
        for key in set().union(*candles) - {
            "timestamp",
            "open",
            "high",
            "low",
            "close",
        }:
            values = [Decimal(str(item[key])) for item in candles if key in item]
            if len(values) != len(candles):
                return False
            metrics[key] = sum(values, Decimal(0))
    return _matching_candle_metrics(
        candle,
        metrics,
        require_equal=require_matching_totals,
        match_open=bool(populated)
        and (
            "timestamp" in candle
            and "timestamp" in metrics
            and pd.Timestamp(candle["timestamp"]) == pd.Timestamp(metrics["timestamp"])
            or has_timestamps(
                covering.timestamp,
                populated[0].timestamp + pd.Timedelta(minutes=populated[0].frequency),
                covered_minutes,
            )
        ),
        match_close=bool(populated)
        and has_timestamps(
            populated[-1].timestamp,
            covering.timestamp + pd.Timedelta(minutes=covering.frequency),
            covered_minutes,
        ),
    )


def _matching_trade_observations(actual, expected):
    """Preserve ordered observations, ignoring partition-local row identifiers."""
    if len(actual) != len(expected):
        return False
    frames = [frame.reset_index(drop=True).copy() for frame in (actual, expected)]
    for frame in frames:
        if "totalTicks" not in frame:
            frame["ticks"] = frame.ticks.fillna(1) if "ticks" in frame else 1
    actual, expected = frames
    columns = [key for key in expected.columns if key not in {"uid", "index", "symbol"}]
    if not set(columns).issubset(actual.columns):
        return False
    actual, expected = actual[columns], expected[columns]
    return (
        (actual.eq(expected) | (actual.isna() & expected.isna()))
        .fillna(False)
        .all()
        .all()
    )


def has_matching_trade_coverage(covering: TradeData, finer: list[TradeData]) -> bool:
    """Verify finer observations and summaries before discarding their copies.

    Match each file to the same representation. A summary describes its chosen
    candle source; aggregated and raw trades can legitimately have different OHLC.
    """
    totals = _coverage_totals((covering.json_data or {}).get("candle"))
    observed = sorted(
        (
            row
            for row in finer
            if row.ok is True or (row.json_data or {}).get("candle") is not None
        ),
        key=lambda row: (row.timestamp, -row.frequency),
    )
    for row in observed:
        if row.timestamp != get_min_time(row.timestamp, f"{row.frequency}min"):
            return False
        if (row.json_data or {}).get("candle") is None and any(
            getattr(row, field).name for field in FileData
        ):
            return False
    file_coverage = False
    for field in FileData:
        if not getattr(covering, field).name:
            continue
        frame = covering.get_data_frame(field)
        summary = _frame_candle(frame, covering)
        actual = _coverage_totals(summary or None)
        if not _matching_totals(actual, totals):
            return False
        if field == covering.get_candle_source_data() and not _matching_candle_metrics(
            summary, (covering.json_data or {}).get("candle") or {}
        ):
            return False
        for frequency in {row.frequency for row in finer}:
            groups = (
                frame.groupby(
                    frame.timestamp.dt.floor(f"{frequency}min"), sort=False
                ).indices
                if len(frame)
                else {}
            )
            for row in finer:
                if row.frequency != frequency:
                    continue
                subset = frame.iloc[groups.get(row.timestamp, [])]
                if row.ok is True or (row.json_data or {}).get("candle") is not None:
                    candle = (row.json_data or {}).get("candle") or {}
                    summary = _frame_candle(subset, row)
                    if not _matching_totals(
                        _coverage_totals(summary or None),
                        _coverage_totals(candle or None),
                    ):
                        return False
                    source = (
                        row.get_candle_source_data()
                        or covering.get_candle_source_data()
                    )
                    if field == source and not _matching_candle_metrics(
                        summary, candle
                    ):
                        return False
                if getattr(row, field).name and not _matching_trade_observations(
                    subset, row.get_data_frame(field)
                ):
                    return False
        file_coverage = True

    selected, nested = [], {}
    end = covering.timestamp + pd.Timedelta(minutes=covering.frequency)
    for row in observed:
        row_end = row.timestamp + pd.Timedelta(minutes=row.frequency)
        if row.timestamp < covering.timestamp or row_end > end:
            return False
        if selected:
            parent = selected[-1]
            parent_end = parent.timestamp + pd.Timedelta(minutes=parent.frequency)
            if row.timestamp < parent_end:
                if row_end > parent_end:
                    return False
                nested.setdefault(parent.pk, []).append(row)
                continue
        selected.append(row)
    # Files proved every finer interval separately, including signed quantities.
    # Whole-partition totals can legitimately include additional trades elsewhere.
    if file_coverage:
        return True
    for parent in selected:
        children = nested.get(parent.pk, [])
        if children and not _matching_summary_coverage(parent, children):
            return False
    return _matching_summary_coverage(covering, selected)
