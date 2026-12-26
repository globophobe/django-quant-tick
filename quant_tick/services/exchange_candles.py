"""Plan exchange candle fetches from stored opens and coverage markers."""

from datetime import datetime, timedelta

from django.db.models import F, Q

from quant_tick.constants import Exchange
from quant_tick.lib import get_complete_interval_end, parse_datetime
from quant_tick.models import ExchangeCandleData, Symbol
from quant_tick.services.hyperliquid_candles import native_close_after

type Window = tuple[datetime, datetime]


def _nearest_minute(timestamp: datetime) -> datetime:
    return (timestamp + timedelta(seconds=30)).replace(second=0, microsecond=0)


class ExchangeCandlePlanner:
    """Plan missing windows newest first, using the venue's coverage rules."""

    def __init__(self, symbol: Symbol, frequency: int, *, resampled: bool):
        self.symbol = symbol
        self.frequency = frequency
        self.interval = timedelta(minutes=frequency)
        # Bitfinex omits zero-trade intervals from its source candles.
        self.sparse_buckets = resampled and symbol.exchange == Exchange.BITFINEX
        self.requires_all_constituents = resampled and not self.sparse_buckets

    def fetch_windows(
        self, start: datetime, end: datetime, *, now: datetime, retry: bool
    ) -> list[Window]:
        requested = self.symbol.clamp_timestamp_range(start, end)
        if requested is None:
            return []
        start, end = requested
        end = min(end, now)
        if self.requires_all_constituents or (self.sparse_buckets and not retry):
            bucket = get_complete_interval_end(start, self.frequency)
            start = bucket + self.interval if bucket < start else bucket
            end = get_complete_interval_end(end, self.frequency)
        if start >= end:
            return []
        if retry:
            return [(start, end)]
        if self.requires_all_constituents:
            return self._missing_buckets(start, end)
        return self._missing_windows(start, end)

    def _missing_buckets(self, start: datetime, end: datetime) -> list[Window]:
        """Only saved aggregates cover a fixed grid, even with old fetch markers."""
        openings = (
            ExchangeCandleData.objects.in_range(self.symbol, self.frequency, start, end)
            .order_by("-timestamp")
            .values_list("timestamp", flat=True)
        )
        gaps = []
        for opening in openings.iterator():
            if (opening - start) % self.interval:
                continue
            if opening + self.interval < end:
                gaps.append((opening + self.interval, end))
            end = opening
        if start < end:
            gaps.append((start, end))
        return gaps

    def _missing_windows(self, start: datetime, end: datetime) -> list[Window]:
        """Native and sparse feeds can have inspected empty prefixes and tails."""
        self.start = start
        self.end = end
        self.latest_opening = end - self.interval
        self.covered_until = start
        self.context_from = start
        self.last_complete_open = None
        self.first_incomplete_open = None
        self.native_openings: dict[datetime, datetime] = {}
        self.gaps: list[Window] = []

        rows = self._stored_candles()
        self.inspected = self._inspected_openings(rows)
        for row in rows:
            self._check_candle(row)
        self._check_tail()
        return self._merged_windows()

    def _stored_candles(self):
        nearby = Q(timestamp__gte=self.start - self.interval)
        if self.symbol.exchange == Exchange.HYPERLIQUID:
            nearby |= native_close_after(self.start)
        return (
            ExchangeCandleData.objects.filter(
                nearby,
                symbol=self.symbol,
                frequency=self.frequency,
                timestamp__lt=self.end,
            )
            .order_by("timestamp")
            .annotate(
                fetched_from=F("json_data___fetched_from"),
                fetched_until=F("json_data___fetched_until"),
                pending_until=F("json_data___native_pending_until"),
                native_close=F("json_data___native_close"),
            )
            .values_list(
                "timestamp",
                "fetched_from",
                "fetched_until",
                "pending_until",
                "native_close",
                named=True,
            )
        )

    def _inspected_openings(self, rows) -> list[Window]:
        """A fetch can only inspect opens that could have closed by its end."""
        return [
            (
                parse_datetime(row.fetched_from),
                parse_datetime(row.fetched_until) - self.interval,
            )
            for row in rows
            if row.fetched_from and row.fetched_until
        ]

    def _check_candle(self, row) -> None:
        # Match at minute precision but keep the actual native open for the fetch.
        opening = _nearest_minute(row.timestamp)
        self.native_openings.setdefault(opening, row.timestamp)
        self._check_gap_before(row.timestamp, opening)

        closing = (
            parse_datetime(row.native_close)
            if row.native_close
            else row.timestamp + self.interval
        )
        if closing > self.end:
            if self.first_incomplete_open is None:
                self.first_incomplete_open = opening
            return

        if row.pending_until:
            pending_until = parse_datetime(row.pending_until)
            if pending_until <= self.end:
                self.gaps.append((row.timestamp, pending_until))
                self.context_from = min(self.context_from, row.timestamp)

        # An early native close still accounts for this interval's opening.
        self.last_complete_open = opening
        self.covered_until = max(self.covered_until, opening + self.interval)
        if row.native_close:
            self.covered_until = max(self.covered_until, _nearest_minute(closing))

    def _check_gap_before(self, timestamp: datetime, opening: datetime) -> None:
        if opening <= self.covered_until:
            return
        if timestamp.replace(second=0, microsecond=0) <= self.covered_until:
            self.covered_until = opening
            return

        bucket = get_complete_interval_end(self.covered_until, self.frequency)
        if bucket > self.latest_opening:
            return
        if self.last_complete_open is None:
            prefix_end = min(opening, self.latest_opening)
            if any(
                lower <= self.covered_until and upper >= prefix_end
                for lower, upper in self.inspected
            ):
                return
        self._add_gap_until(opening + self.interval)

    def _add_gap_until(self, end: datetime) -> None:
        start = min(self.covered_until, self.latest_opening)
        self.gaps.append((start, min(end, self.end)))

    def _check_tail(self) -> None:
        if self._tail_was_inspected():
            return
        if self.start <= self.latest_opening:
            if self._may_have_later_open():
                self._add_gap_until(self.end)
            return

        # A native close can complete a Hyperliquid bar in a sub-interval request.
        if (
            self.symbol.exchange == Exchange.HYPERLIQUID
            and self.covered_until < self.end
            and not any(
                lower <= self.start and upper + self.interval >= self.end
                for lower, upper in self.inspected
            )
        ):
            self.gaps.append((self.start, self.end))

    def _tail_was_inspected(self) -> bool:
        last = self.last_complete_open
        if last is not None and last >= self.latest_opening:
            return True
        # Only a continuous chain from the last stored open can cover the tail.
        inspected_until = max(self.start, last or self.start)
        for lower, upper in sorted(self.inspected):
            if lower > inspected_until:
                break
            if upper >= inspected_until:
                inspected_until = upper
                if inspected_until >= self.latest_opening:
                    return True
        return False

    def _may_have_later_open(self) -> bool:
        last = self.last_complete_open
        if last is None:
            return True
        if self.first_incomplete_open == last + self.interval:
            return False
        if last < get_complete_interval_end(self.latest_opening, self.frequency):
            return True
        # After an aligned 10:00 hourly open, probe from 11:30, when a
        # shifted 10:30 candle could have closed.
        if self.latest_opening - last >= self.interval / 2:
            return True
        return last < self.latest_opening and last != get_complete_interval_end(
            last, self.frequency
        )

    def _merged_windows(self) -> list[Window]:
        """Include a neighbor on each side so shifted opens survive a gap repair."""
        windows = []
        for lower, upper in sorted(self.gaps):
            lower = max(self.context_from, lower - self.interval)
            native = self.native_openings.get(lower, lower)
            lower = max(self.context_from, min(lower, native))
            upper = min(self.end, upper + self.interval)
            if windows and lower <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], upper))
            else:
                windows.append((lower, upper))
        windows.reverse()
        return windows
