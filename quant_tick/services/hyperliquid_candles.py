"""Resolve Hyperliquid and QuickNode overlaps before the exchange candle write."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import batched
from typing import TYPE_CHECKING

import pandas as pd
from django.db import models
from django.db.models import Q, QuerySet
from django.db.models.fields.json import KeyTextTransform
from django.db.models.functions import Cast
from django.db.models.lookups import GreaterThan, GreaterThanOrEqual

from quant_tick.lib import get_overlapping_opens, parse_datetime

if TYPE_CHECKING:
    from quant_tick.models import ExchangeCandleData


@dataclass
class Reconciliation:
    """Rows to insert, eligible replacements, displaced fallbacks and marker updates."""

    incoming: list[ExchangeCandleData]
    replaceable: QuerySet
    fallback_ids: set[int] = field(default_factory=set)
    retained: list[ExchangeCandleData] = field(default_factory=list)


def native_close_after(timestamp):
    """Use the UTC text index to narrow candidates, then compare actual instants.

    Stored closes use either Z or +00:00. The whole-second prefix admits both
    spellings and fractional seconds. The typed comparison decides coverage.
    """
    timestamp = parse_datetime(timestamp)
    close = KeyTextTransform("_native_close", "json_data")
    return Q(
        GreaterThanOrEqual(close, timestamp.strftime("%Y-%m-%dT%H:%M:%S")),
        GreaterThan(
            Cast(close, models.DateTimeField()),
            Cast(models.Value(timestamp), models.DateTimeField()),
        ),
        json_data__has_key="_native_close",
    )


class HyperliquidCandleReconciler:
    """Completed native intervals take precedence over overlapping QuickNode bars."""

    def __init__(
        self,
        stored: QuerySet,
        frequency: int,
        attrs: dict,
        coverage_start,
        coverage_end,
        *,
        replace_window: bool,
    ):
        self.stored = stored
        self.frequency = frequency
        self.interval = pd.Timedelta(minutes=frequency)
        self.sources = attrs["candle_sources"]
        self.native_closes = attrs.get("native_closes", {})
        self.native_overlaps = attrs.get("native_overlaps", [])
        self.pending = attrs.get("native_pending_until", {})
        self.native_start = parse_datetime(
            attrs.get("native_coverage_start", coverage_start)
        )
        self.coverage_start = coverage_start
        self.coverage_end = coverage_end
        self.replace_window = replace_window

    def reconcile(self, rows, covered_rows) -> Reconciliation:
        covered = self._protect_native_history(covered_rows)
        native_buckets, fallback_opens = self._tag_incoming(rows)
        stored_native_buckets = set()
        fallback_ids = set()
        retained = []
        for row in self._overlap_candidates(rows, covered):
            if self._is_native(row):
                buckets = self._fallback_buckets(
                    row.timestamp, row.json_data.get("_native_close")
                )
                stored_native_buckets.update(buckets)
                if buckets & fallback_opens or row.timestamp in self.native_overlaps:
                    retained.append(row)
            elif row.timestamp in native_buckets:
                fallback_ids.add(row.pk)

        plan = Reconciliation(
            incoming=[
                row
                for row in rows
                if row.json_data["_candle_source"] == "native"
                or row.timestamp not in stored_native_buckets
            ],
            replaceable=covered.exclude(pk__in=[row.pk for row in retained]),
            fallback_ids=fallback_ids,
            retained=retained,
        )
        self._refresh_deadlines(plan, covered)
        return plan

    @staticmethod
    def _is_native(row):
        # Before source tags, only QuickNode rows carried quote turnover.
        source = row.json_data.get("_candle_source")
        return source == "native" or (source is None and row.volume is None)

    def _protect_native_history(self, covered_rows):
        """QuickNode coverage can extend past native retention."""
        stored_native = Q(
            json_data___candle_source="native", json_data___candle_source__isnull=False
        ) | Q(json_data___candle_source__isnull=True, volume__isnull=True)
        returned_native_opens = [
            at for at, source in self.sources.items() if source == "native"
        ]
        return covered_rows.exclude(
            Q(timestamp__lt=self.native_start)
            & ~Q(timestamp__in=returned_native_opens)
            & stored_native
        )

    def _fallback_buckets(self, at, closing):
        return set(
            get_overlapping_opens(at, closing or at + self.interval, self.frequency)
        )

    def _tag_incoming(self, rows):
        # A predecessor outside this fetch is only context. Only a persisted
        # native observation can displace an earlier fallback outside coverage.
        native_buckets = {
            bucket
            for at in self.native_overlaps
            for bucket in self._fallback_buckets(at, self.native_closes.get(at))
            if self.coverage_start <= bucket < self.coverage_end
        }
        fallback_opens = set()
        for row in rows:
            at = row.timestamp
            source = self.sources[at]
            row.json_data["_candle_source"] = source
            if source == "native":
                native_buckets.update(
                    self._fallback_buckets(at, self.native_closes.get(at))
                )
            else:
                fallback_opens.add(at)
        return native_buckets, fallback_opens

    def _overlap_bounds(self, rows):
        """Merge neighboring search ranges while leaving gaps in sparse history."""
        bounds = []
        for at in sorted({row.timestamp for row in rows} | set(self.native_overlaps)):
            lower = at - self.interval
            upper = max(
                at + self.interval, self.native_closes.get(at, at + self.interval)
            )
            if bounds and lower <= bounds[-1][1]:
                bounds[-1] = bounds[-1][0], max(upper, bounds[-1][1])
            else:
                bounds.append((lower, upper))
        return bounds

    def _overlap_candidates(self, rows, covered):
        """Read neighboring intervals that survive the native retry."""
        candidates = self.stored.only(
            "pk", "timestamp", "frequency", "volume", "json_data"
        )
        if self.replace_window:
            replacements = covered.filter(timestamp__gte=self.native_start)
            candidates = candidates.exclude(pk__in=replacements.values("pk"))

        # Each range adds two OR branches. Limit query depth on SQLite.
        seen = set()
        for batch in batched(self._overlap_bounds(rows), 64):
            near = Q()
            for lower, upper in batch:
                near |= Q(timestamp__range=(lower, upper))
                near |= Q(
                    native_close_after(lower + self.interval), timestamp__lt=upper
                )
            for row in candidates.filter(near):
                # A long native candle can overlap more than one batch.
                if row.pk not in seen:
                    seen.add(row.pk)
                    yield row

    def _refresh_deadlines(self, plan: Reconciliation, covered):
        """Mark provisional fallbacks and revisit expired deadlines on surviving rows."""
        for row in plan.incoming:
            if (
                row.json_data["_candle_source"] == "quicknode"
                and row.timestamp in self.pending
            ):
                row.json_data["_native_pending_until"] = self.pending[
                    row.timestamp
                ].isoformat()
        if self.replace_window:
            return

        returned = {row.timestamp for row in plan.incoming}
        for row in covered.filter(json_data__has_key="_native_pending_until").exclude(
            pk__in=plan.fallback_ids
        ):
            if (
                row.timestamp in returned
                or parse_datetime(row.json_data["_native_pending_until"])
                > self.coverage_end
            ):
                continue
            deadline = self.pending.get(row.timestamp)
            if deadline is None:
                row.json_data.pop("_native_pending_until")
            else:
                row.json_data["_native_pending_until"] = deadline.isoformat()
            plan.retained.append(row)
