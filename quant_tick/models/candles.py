import logging
import pickle
import re
from collections.abc import Callable, Generator, Iterator
from contextlib import nullcontext
from datetime import datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from tempfile import SpooledTemporaryFile

import pandas as pd
from django.db import models, transaction
from django.utils.translation import gettext_lazy as _
from pandas import DataFrame
from polymorphic.models import PolymorphicModel

from quant_tick.constants import FileData
from quant_tick.lib import (
    aggregate_candle,
    filter_by_timestamp,
    get_current_time,
    get_min_time,
    get_next_cache,
    is_decimal_close,
    merge_cache,
    parse_datetime,
    to_utc_datetime,
)
from quant_tick.lib.candles import set_variance_prices, variance_prices
from quant_tick.lib.volume_brackets import parse_volume_brackets

from .base import AbstractCodeName, BigDecimalField, JSONField
from .trades import TradeData

logger = logging.getLogger(__name__)


def camel_to_snake(value: str) -> str:
    """Convert camelCase to snake_case."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()


class Candle(AbstractCodeName, PolymorphicModel):
    """Base candle model with optional json_data.volume_brackets quote cutoffs."""

    symbol = models.ForeignKey(
        "quant_tick.Symbol",
        on_delete=models.CASCADE,
        verbose_name=_("symbol"),
    )
    date_from = models.DateField(_("date from"), null=True)
    date_to = models.DateField(_("date to"), null=True)
    json_data = JSONField(_("json data"), default=dict)
    is_active = models.BooleanField(_("active"), default=True)

    def initialize(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
        *,
        max_gap: timedelta = timedelta(0),
        source_ids: dict[int, datetime] | None = None,
    ) -> tuple[datetime, datetime, dict]:
        """Clamp the requested range to available trade and cache data."""
        timestamp_range = self.symbol.clamp_timestamp_range(
            timestamp_from, timestamp_to
        )
        if timestamp_range is None:
            return timestamp_to, timestamp_to, {}
        timestamp_from, timestamp_to = timestamp_range
        # Is there a specific date from?
        if self.date_from:
            min_timestamp_from = parse_datetime(self.date_from)
            ts_from = max(timestamp_from, min_timestamp_from)
        else:
            ts_from = timestamp_from
        # Is there a specific date to?
        if self.date_to:
            max_timestamp_to = parse_datetime(self.date_to)
            ts_to = min(timestamp_to, max_timestamp_to)
        else:
            ts_to = timestamp_to
        # Does it have trade data?
        first_trade = (
            TradeData.objects.filter(symbol=self.symbol).only("timestamp").first()
        )
        if first_trade and ts_from < first_trade.timestamp:
            ts_from = first_trade.timestamp
        last_trade = (
            TradeData.objects.filter(symbol=self.symbol)
            .only("timestamp", "frequency")
            .last()
        )
        if last_trade:
            max_ts_to = min(
                last_trade.timestamp + pd.Timedelta(f"{last_trade.frequency}min"),
                ts_to,
            )
        else:
            max_ts_to = ts_to
        ts_to = min(max_ts_to, ts_to)
        # Does it have a cache?
        candle_cache = self.get_candle_cache(ts_from, ts_to, retry)
        if candle_cache:
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if retry:
                ts_from = self.get_retry_timestamp_from(ts_from, cache_end)
            else:
                # Gap: requested start is after cache end
                if ts_from > cache_end:
                    ts_from = ts_to  # Force no processing
                else:
                    ts_from = cache_end
            data = candle_cache.json_data
            if retry and data.get("next"):
                ts_from = min(ts_from, cache_end)
            if ts_from < ts_to:
                self._restore_cached_inputs(
                    data, cache_end, max_gap, source_ids, requested_from=timestamp_from
                )
        else:
            data = self.get_initial_cache(ts_from)
        return ts_from, ts_to, data

    def get_candle_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
    ):
        """Get candle cache."""
        queryset = CandleCache.objects.filter(candle=self).only(
            "timestamp",
            "frequency",
            "json_data",
        )
        if not retry:
            return (
                queryset.filter(timestamp__lte=timestamp_to)
                .order_by("-timestamp")
                .first()
            )
        for candle_cache in (
            queryset.filter(timestamp__lte=timestamp_from)
            .order_by("-timestamp")
            .iterator()
        ):
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if cache_end <= timestamp_from:
                return candle_cache
        return None

    def get_initial_cache(self, timestamp: datetime) -> dict:
        """Hook for the initial cache state."""
        return {}

    def get_retry_timestamp_from(
        self, timestamp_from: datetime, cache_end: datetime
    ) -> datetime:
        """Return timestamp for retry."""
        return cache_end

    def get_cache_data(self, timestamp: datetime, data: dict) -> dict:
        """Hook for per-slice cache updates."""
        return data

    def validate_cached_inputs(
        self, timestamp: datetime, data: dict, *, max_gap: timedelta = timedelta(0)
    ) -> None:
        """Check any inputs reused from an existing checkpoint."""

    def get_source_timestamp_from(self, timestamp: datetime, data: dict) -> datetime:
        pending = (data or {}).get("next", {})
        return min(timestamp, parse_datetime(pending.get("timestamp", timestamp)))

    def get_retained_source_ids(self, timestamp, data, source_ids, raw_from):
        return {key: end for key, end in source_ids.items() if end > raw_from}

    def get_collection_range(self, timestamp_from, timestamp_to, retry):
        return timestamp_from, timestamp_to

    def get_replay_timestamp_from(self, timestamp, data):
        return timestamp

    def get_incomplete_candle(
        self, timestamp: datetime, data: list, cache_data: dict
    ) -> tuple[list, dict]:
        """Emit a pending candle before a calendar reset, if the type requires it."""
        return data, cache_data

    def candles(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        retry: bool = False,
        assert_lease_owned: Callable[[], None] | None = None,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> None:
        """Aggregate observed trades, stopping at missing partitions by default.

        Callbacks allow gaps up to max_gap; larger gaps stop iteration. Error
        logs report both cases to Sentry. Cache endpoints record processed
        partitions, not continuous coverage. Management commands remain strict.
        Retries prepare replacements in a temporary spool before one atomic
        write, keeping source reads outside database locks. Concurrent writes
        invalidate prepared state. The symbol lock also fences replacement of
        the immutable source partitions and absent intervals used by each write,
        including pending candles and adaptive threshold history. Checkpoints
        retain immutable source IDs and fingerprints of consumed slices, including
        absent prefixes and gaps preceding a pending candle. Until the next candle
        completes, the preceding consumed tail remains a dependency too. Unchanged
        sources avoid rereads; replacement partitions must reproduce every slice
        independent of today's gap tolerance. Validation reads each compacted file
        once and compares timestamp instants independently of Parquet precision.
        Legacy state checks the pending fixed window or replays threshold trades
        from the current reset period or recorded series start once, including
        earlier quiet partitions. Ambiguous starts require an explicit rebuild.
        Completed threshold prefixes are compared in one pass. Closed quiet fixed
        windows release their source dependencies just like windows containing trades.
        Changed inputs require retry. Retry writes recheck the requested range even
        when missing source partitions shortened the prepared range.
        """
        parse_volume_brackets(self.json_data.get("volume_brackets"))
        with (
            SpooledTemporaryFile(max_size=1024 * 1024)
            if retry
            else nullcontext() as prepared
        ):
            try:
                self._collect_candles(
                    timestamp_from,
                    timestamp_to,
                    retry,
                    assert_lease_owned,
                    max_gap=max_gap,
                    prepared=prepared,
                )
            finally:
                self.__dict__.pop("_source_ids", None)
                self.__dict__.pop("_source_segments", None)
                self.__dict__.pop("_completed_window_end", None)
                self.__dict__.pop("_window_anchor", None)

    def _cache_revision(self):
        return (
            CandleCache.objects.filter(candle=self)
            .order_by("-pk")
            .values_list("pk", flat=True)
            .first()
        )

    def _lock_write(self, revision, source_ids, source_from, source_to, watermark):
        """Check caches and immutable source rows with the symbol lock held."""
        Candle.objects.non_polymorphic().select_for_update().only("pk").get(pk=self.pk)
        if self._cache_revision() != revision:
            raise RuntimeError(
                "Candle state changed during aggregation; retry collection"
            )
        if self._source_changed(source_ids, source_from, source_to, watermark):
            raise RuntimeError(
                "Trade source changed during aggregation; retry collection"
            )

    def _source_changed(self, source_ids, source_from, source_to, watermark):
        ids = list(source_ids)
        for start in range(0, len(ids), 1000):
            chunk = ids[start : start + 1000]
            if TradeData.objects.filter(pk__in=chunk).count() != len(chunk):
                return True
        return (
            TradeData.objects.overlapping(
                self.symbol, source_from, source_to, (1, 60, 1440)
            )
            .filter(pk__gt=watermark)
            .exists()
        )

    def _source_fingerprint(self, frame, summary=None):
        if summary is not None:
            return {"summary": dict(summary)}
        if frame.empty:
            return {"digest": "empty"}
        frame = frame.copy()
        # Parquet compaction may change datetime units without changing an instant.
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True).astype(
            "datetime64[ns, UTC]"
        )
        frame["ticks"] = frame.get("ticks", pd.Series(1, index=frame.index)).fillna(1)

        def numeric_text(value):
            text = format(value, "f")
            return text.rstrip("0").rstrip(".") if "." in text else text

        for column in frame:
            frame[column] = frame[column].map(
                lambda value: (
                    numeric_text(value) if isinstance(value, Decimal) else value
                )
            )
        frame["ticks"] = frame.ticks.map(
            lambda value: numeric_text(Decimal(str(value)))
        )
        values = pd.util.hash_pandas_object(
            frame.reindex(columns=sorted(frame.columns)), index=False
        ).values.tobytes()
        return {"digest": "sha256:" + sha256(values).hexdigest()}

    def _restore_cached_inputs(
        self, data, cache_end, max_gap, source_ids, *, requested_from
    ):
        """Reuse unchanged immutable inputs; revalidate changed partitions once.

        Segment fingerprints include consumed prefixes, not just the tail of
        the pending candle. Compaction can change row IDs without changing that
        evidence. Checkpoint restoration needs no Parquet reads when IDs match.
        """
        sources = data.get("sources")
        if not hasattr(self, "_source_segments"):
            self._source_segments = []
        if source_ids is None:
            source_ids = {}
        if sources:
            ids = {
                int(key): parse_datetime(end) for key, end in sources["rows"].items()
            }
            self._source_segments = list(sources["segments"])
            changed = self._source_changed(
                ids, sources["from"], cache_end, sources["watermark"]
            )
            if changed:
                self.validate_cached_inputs(cache_end, data, max_gap=max_gap)

                @lru_cache(maxsize=1)
                def read_partition(row):
                    return row.get_data_frame(self.json_data["source_data"])

                for segment in self._source_segments:
                    frames = []
                    covered_until = segment["from"]
                    # A tolerated gap is evidence too. Scan its entire range even
                    # when today's strict iterator would stop at its first hole.
                    rows = TradeData.objects.overlapping(
                        self.symbol, segment["from"], segment["to"], (1, 60, 1440)
                    ).order_by("timestamp")
                    for row in rows:
                        upper = min(
                            segment["to"],
                            row.timestamp + timedelta(minutes=row.frequency),
                        )
                        if upper <= covered_until:
                            continue
                        lower = max(covered_until, row.timestamp)
                        source_ids[row.pk] = row.timestamp + timedelta(
                            minutes=row.frequency
                        )
                        frame = read_partition(row)
                        if frame is not None and not frame.empty:
                            frames.append(filter_by_timestamp(frame, lower, upper))
                        covered_until = upper
                    frame = (
                        pd.concat(frames, ignore_index=True)
                        if frames
                        else pd.DataFrame()
                    )
                    summary = (
                        self._aggregate_candle(frame)
                        if "summary" in segment and not frame.empty
                        else None
                    )
                    actual = self._source_fingerprint(frame, summary)
                    expected = {
                        key: segment[key]
                        for key in ("summary", "digest")
                        if key in segment
                    }
                    if actual != expected:
                        raise ValueError(
                            "Saved trades do not match the cached inputs; retry collection"
                        )
            else:
                source_ids.update(ids)
            pending = data.get("next", {})
            if "open" not in pending:
                return
            try:
                variance_prices(pending)
            except ValueError:
                pass
            else:
                return
        self._restore_partial_inputs(
            data,
            cache_end,
            max_gap=max_gap,
            source_ids=source_ids,
            requested_from=requested_from,
        )
        self.validate_cached_inputs(cache_end, data, max_gap=max_gap)

    def _restore_partial_inputs(
        self, cache_data, cache_end, *, max_gap, source_ids, requested_from
    ):
        pending = (cache_data or {}).get("next")
        if pending and "open" not in pending:
            return
        if not pending and "sample_value" not in cache_data:
            return
        pending_start = parse_datetime(pending["timestamp"]) if pending else cache_end
        start = pending_start
        completed = []
        if "window" in self.json_data and not cache_data.get("sources"):
            start = self.get_window_start(pending_start)
            first_cache = CandleCache.objects.filter(candle=self).first()
            if (
                first_cache is not None
                and first_cache.timestamp == start
                and requested_from < start
                and TradeData.objects.overlapping(
                    self.symbol, requested_from, start, (1, 60, 1440)
                ).exists()
            ):
                raise ValueError(
                    "Saved trades before the first checkpoint cannot be validated; retry collection"
                )
        elif "window" not in self.json_data:
            # Old checkpoints cannot prove which earlier partitions were quiet,
            # or which rows a preceding candle consumed in a shared partition.
            first_cache = (
                CandleCache.objects.filter(candle=self, timestamp__lt=cache_end)
                .order_by("timestamp")
                .first()
            )
            if first_cache is not None:
                start = first_cache.timestamp
            start = self.get_replay_timestamp_from(start, cache_data)
            completed = list(
                CandleData.objects.filter(
                    candle=self, timestamp__gte=start, timestamp__lt=cache_end
                ).order_by("timestamp", "pk")
            )
        if start < pending_start and "window" in self.json_data:
            first = (
                TradeData.objects.overlapping(
                    self.symbol, start, cache_end, (1, 60, 1440)
                )
                .order_by("timestamp")
                .first()
            )
            if first is not None and first.timestamp > start:
                self._source_segments.append(
                    {"from": start, "to": first.timestamp, "digest": "empty"}
                )
                start = first.timestamp
        frames = []
        processed_until = start
        for lower, upper, trade_data in self.iter_all(
            start, cache_end, max_gap=max_gap, require_all=True
        ):
            if not cache_data.get("sources") and lower > processed_until:
                self._source_segments.append(
                    {"from": processed_until, "to": lower, "digest": "empty"}
                )
            if source_ids is not None:
                source_ids[trade_data.pk] = trade_data.timestamp + timedelta(
                    minutes=trade_data.frequency
                )
            frames.append(self.get_data_frame(lower, upper, trade_data))
            if not cache_data.get("sources"):
                self._source_segments.append(
                    {
                        "from": lower,
                        "to": upper,
                        **self._source_fingerprint(frames[-1]),
                    }
                )
            processed_until = upper
        frames = [frame for frame in frames if not frame.empty]
        if processed_until < cache_end or (pending and not frames):
            raise ValueError(
                "Saved trades are unavailable to rebuild the partial candle"
            )
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        # Reconstruct the completed prefix, then use every remaining trade.
        # Selecting just the saved tail count hides late arrivals before that tail.
        counts = (
            df.get("totalTicks", df.get("ticks", pd.Series(1, index=df.index)))
            .fillna(1)
            .cumsum()
        )
        consumed = total_ticks = 0
        completed_ticks = (counts.iloc[-1] if len(counts) else 0) - (
            pending["ticks"] if pending else 0
        )
        for previous in completed:
            # A later candle can open before this checkpoint but close after it.
            if total_ticks == completed_ticks:
                break
            total_ticks += previous.ticks
            stop = counts.searchsorted(total_ticks, side="right")
            if stop <= consumed or counts.iloc[stop - 1] != total_ticks:
                raise ValueError("Saved trades do not match the completed prefix")
            rebuilt = self._aggregate_candle(df.iloc[consumed:stop])
            for key, value in rebuilt.items():
                field = camel_to_snake(key)
                if field in CandleData.DATA_FIELDS or key == "timestamp":
                    expected = getattr(previous, field)
                elif key in previous.extra_data:
                    expected = previous.extra_data[key]
                else:
                    continue
                if key == "timestamp":
                    # PostgreSQL stores candle opens at microsecond precision;
                    # the source trades retain their original nanoseconds.
                    value, expected = to_utc_datetime(value), to_utc_datetime(expected)
                if key == "realizedVariance" and is_decimal_close(
                    value,
                    expected,
                    epsilon=max(abs(value), abs(expected)) * Decimal("1e-12")
                    + Decimal("1e-24"),
                ):
                    continue
                if value != expected:
                    raise ValueError("Saved trades do not match the completed prefix")
            consumed = stop
        df = df.iloc[consumed:]
        if not pending:
            if not df.empty:
                raise ValueError(
                    "Saved trades do not match the completed prefix; retry collection"
                )
            return
        if df.empty:
            raise ValueError("Saved trades do not match the partial candle")
        rebuilt = self._aggregate_candle(df, timestamp=pending_start)
        for key, value in pending.items():
            if key == "realizedVariance" and is_decimal_close(
                rebuilt[key],
                value,
                epsilon=max(abs(rebuilt[key]), abs(value)) * Decimal("1e-12")
                + Decimal("1e-24"),
            ):
                continue
            if rebuilt.get(key) != value:
                raise ValueError(
                    "Saved trades do not match the partial candle; retry collection"
                )
        set_variance_prices(pending, *variance_prices(rebuilt))

    def _collect_candles(
        self,
        timestamp_from,
        timestamp_to,
        retry,
        assert_lease_owned,
        *,
        max_gap,
        prepared,
    ):
        with TradeData.storage_transaction(self.symbol):
            revision = self._cache_revision()
            # Wait for earlier source writes: sequence ids order allocation, not
            # commits. Later writes for this symbol must then have a newer id.
            watermark = (
                TradeData.objects.order_by("-pk").values_list("pk", flat=True).first()
                or 0
            )
        timestamp_from, timestamp_to = self.get_collection_range(
            timestamp_from, timestamp_to, retry
        )
        source_ids = self._source_ids = {}
        self._source_segments = []
        min_ts_from, max_ts_to, cache_data = self.initialize(
            timestamp_from,
            timestamp_to,
            retry,
            max_gap=max_gap,
            source_ids=source_ids,
        )
        if min_ts_from >= max_ts_to:
            return
        source_from = min(
            timestamp_from,
            self.get_source_timestamp_from(min_ts_from, cache_data),
            cache_data.get("sources", {}).get("from", min_ts_from),
            self._source_segments[0]["from"] if self._source_segments else min_ts_from,
        )
        if retry:
            timestamp_delete_from = self.get_retry_timestamp_delete_from(
                min_ts_from, cache_data
            )
        processed_until = min_ts_from
        if (
            not self._source_segments
            and source_from < min_ts_from
            and not TradeData.objects.overlapping(
                self.symbol, source_from, min_ts_from, (1, 60, 1440)
            ).exists()
        ):
            self._source_segments.append(
                {"from": source_from, "to": min_ts_from, "digest": "empty"}
            )
        prepared_count = 0
        for ts_from, ts_to, trade_data in self.iter_all(
            min_ts_from, max_ts_to, max_gap=max_gap, require_all=retry
        ):
            source_ids[trade_data.pk] = trade_data.timestamp + timedelta(
                minutes=trade_data.frequency
            )
            trade_candle = self.get_trade_candle(ts_from, ts_to, trade_data)
            df = (
                pd.DataFrame([])
                if trade_candle is not None
                else self.get_data_frame(ts_from, ts_to, trade_data)
            )
            if (
                ts_from > processed_until
                and not TradeData.objects.overlapping(
                    self.symbol, processed_until, ts_from, (1, 60, 1440)
                ).exists()
            ):
                self._source_segments.append(
                    {"from": processed_until, "to": ts_from, "digest": "empty"}
                )
            self._source_segments.append(
                {
                    "from": ts_from,
                    "to": ts_to,
                    **self._source_fingerprint(df, trade_candle),
                }
            )
            boundary_data, cache_data = self.get_incomplete_candle(
                ts_from, [], cache_data
            )
            cache_data = self.get_cache_data(ts_from, cache_data)
            data, cache_data = self.aggregate(
                ts_from,
                ts_to,
                df,
                cache_data,
                trade_candle=trade_candle,
            )
            completed_until = getattr(self, "_completed_window_end", None)
            if boundary_data or data or completed_until is not None:
                pending_from = cache_data.get("next", {}).get("timestamp", ts_to)
                if completed_until is not None:
                    pending_from = min(pending_from, completed_until)
                retained = [
                    segment
                    for segment in self._source_segments
                    if segment["to"] > pending_from
                ]
                if (
                    "window" in self.json_data
                    and trade_candle is None
                    and ts_from < pending_from < ts_to
                ):
                    retained[-1] = {
                        "from": pending_from,
                        "to": ts_to,
                        **self._source_fingerprint(
                            filter_by_timestamp(df, pending_from, ts_to)
                        ),
                    }
                if not retained and "window" not in self.json_data:
                    retained = self._source_segments[-1:]
                self._source_segments = retained
            # Keep the consumed prefix until another candle completes. A new
            # trade there can change the next threshold crossing or fixed open.
            raw_from = (
                self._source_segments[0]["from"] if self._source_segments else ts_to
            )
            retained_from = self.get_source_timestamp_from(raw_from, cache_data)
            retained_rows = {
                str(key): end
                for key, end in self.get_retained_source_ids(
                    ts_to, cache_data, source_ids, raw_from
                ).items()
            }
            if retained_rows or self._source_segments:
                cache_data["sources"] = {
                    "from": retained_from,
                    "watermark": watermark,
                    "rows": retained_rows,
                    "segments": list(self._source_segments),
                }
            else:
                cache_data.pop("sources", None)
            if prepared is not None:
                pickle.dump(
                    (ts_from, ts_to, cache_data, boundary_data + data), prepared
                )
                prepared_count += 1
            else:
                with TradeData.storage_transaction(self.symbol, assert_lease_owned):
                    self._lock_write(
                        revision, source_ids, source_from, ts_to, watermark
                    )
                    self.write_cache(ts_from, ts_to, cache_data)
                    self.write_data(ts_from, ts_to, boundary_data + data)
                    revision = self._cache_revision()
                    source_from = retained_from
                    for key in list(source_ids):
                        if str(key) not in retained_rows:
                            del source_ids[key]
            ts = ts_to.replace(tzinfo=None)
            logger.info(f"Candle {self}: {ts}")
            processed_until = ts_to
        if retry and processed_until < max_ts_to:
            raise ValueError(
                "Candle retry stopped before all requested trade partitions were read"
            )
        if prepared is not None:
            prepared.seek(0)
            with TradeData.storage_transaction(self.symbol, assert_lease_owned):
                self._lock_write(
                    revision, source_ids, source_from, timestamp_to, watermark
                )
                self.on_retry(
                    min_ts_from, max_ts_to, timestamp_delete_from=timestamp_delete_from
                )
                for _ in range(prepared_count):
                    ts_from, ts_to, cache_data, data = pickle.load(prepared)
                    self.write_cache(ts_from, ts_to, cache_data)
                    self.write_data(ts_from, ts_to, data)

    def get_retry_timestamp_delete_from(
        self, timestamp_from: datetime, cache_data: dict | None
    ) -> datetime:
        """Return the first persisted candle timestamp made unsafe by retry."""
        next_data = (cache_data or {}).get("next")
        if not isinstance(next_data, dict):
            return timestamp_from

        next_timestamp = next_data.get("timestamp")
        if isinstance(next_timestamp, str):
            next_timestamp = parse_datetime(next_timestamp)
        elif isinstance(next_timestamp, pd.Timestamp):
            next_timestamp = next_timestamp.to_pydatetime()

        if isinstance(next_timestamp, datetime):
            return min(timestamp_from, next_timestamp)
        return timestamp_from

    def on_retry(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        timestamp_delete_from: datetime | None = None,
    ) -> None:
        """Delete prior rows inside the prepared retry's replacement transaction."""
        timestamp_delete_from = timestamp_delete_from or timestamp_from
        with transaction.atomic():
            self.delete_overlapping_cache(timestamp_from, timestamp_to)
            CandleData.objects.filter(
                candle=self, timestamp__gte=timestamp_delete_from
            ).delete()

    def get_overlapping_cache_ids(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
    ) -> list[int]:
        """Return cache ids overlapping the retry window."""
        cache_ids = []
        for candle_cache in (
            CandleCache.objects.filter(candle=self, timestamp__lt=timestamp_to)
            .only("id", "timestamp", "frequency")
            .iterator()
        ):
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if cache_end > timestamp_from:
                cache_ids.append(candle_cache.id)
        return cache_ids

    def get_cache_ids_from_boundary(self, timestamp_from: datetime) -> list[int]:
        """Return cache ids whose cached interval extends past timestamp_from."""
        cache_ids = []
        for candle_cache in (
            CandleCache.objects.filter(candle=self)
            .only("id", "timestamp", "frequency")
            .iterator()
        ):
            cache_end = candle_cache.timestamp + pd.Timedelta(
                f"{candle_cache.frequency}min"
            )
            if cache_end > timestamp_from:
                cache_ids.append(candle_cache.id)
        return cache_ids

    def delete_cache_from_boundary(self, timestamp_from: datetime) -> int:
        """Delete cache whose cached interval extends past timestamp_from."""
        cache_ids = self.get_cache_ids_from_boundary(timestamp_from)
        if not cache_ids:
            return 0
        deleted, _ = CandleCache.objects.filter(id__in=cache_ids).delete()
        return deleted

    def delete_overlapping_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        cache_ids: list[int] | None = None,
    ) -> int:
        """Delete cache overlapping the retry window."""
        cache_ids = (
            self.get_overlapping_cache_ids(timestamp_from, timestamp_to)
            if cache_ids is None
            else cache_ids
        )
        if not cache_ids:
            return 0
        deleted, _ = CandleCache.objects.filter(id__in=cache_ids).delete()
        return deleted

    def iter_all(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
        require_all: bool = False,
    ) -> Generator[tuple[datetime, datetime, TradeData], None, None]:
        """Yield slices until a gap exceeds max_gap; zero preserves strict reads."""
        max_ts_to = get_min_time(get_current_time(), value="1min")
        ts_to = min(timestamp_to, max_ts_to)
        if timestamp_from < ts_to:
            queryset = (
                TradeData.objects.overlapping(
                    self.symbol,
                    timestamp_from,
                    ts_to,
                    (1, 60, 1440),
                )
                .order_by("timestamp")
                .only("timestamp", "frequency", *list(FileData))
            )
            expected_from = timestamp_from
            for obj in queryset.iterator(chunk_size=100):
                obj_from = obj.timestamp
                obj_to = obj.timestamp + pd.Timedelta(f"{obj.frequency}min")
                if obj_to <= expected_from:
                    continue
                if obj_from > expected_from:
                    if max_gap <= timedelta(0):
                        logger.warning(
                            "Candle %s stopped on TradeData gap: expected next timestamp %s but found %s",
                            self,
                            expected_from,
                            obj_from,
                        )
                        break
                    gap = obj_from - expected_from
                    missing_minutes = gap.total_seconds() / 60
                    oversized = gap > max_gap
                    action = "stopped on oversized" if oversized else "skipping"
                    logger.error(
                        "Candle %s (%s %s) %s TradeData gap: %s to %s (%s missing minutes; limit %s)",
                        self,
                        self.symbol.exchange,
                        self.symbol.api_symbol,
                        action,
                        expected_from,
                        obj_from,
                        missing_minutes,
                        max_gap,
                    )
                    if oversized:
                        break
                # Clamp to requested range
                td_from = max(obj_from, expected_from)
                td_to = min(obj_to, ts_to, max_ts_to)
                if td_from < td_to:
                    if self.can_aggregate(td_from, td_to, max_gap=max_gap):
                        yield td_from, td_to, obj
                    elif require_all and (
                        CandleData.objects.filter(
                            candle=self, timestamp__gte=td_from, timestamp__lt=td_to
                        ).exists()
                        or self.get_overlapping_cache_ids(td_from, td_to)
                    ):
                        raise ValueError(
                            "Candle retry cannot aggregate a partition with unavailable warmup"
                        )
                expected_from = obj_to

    def get_data_frame(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        trade_data: TradeData,
    ) -> DataFrame:
        """Load and clip one TradeData slice."""
        df = trade_data.get_data_frame(self.json_data["source_data"])
        if df is not None and len(df):
            return filter_by_timestamp(df, timestamp_from, timestamp_to).reset_index(
                drop=True
            )
        return pd.DataFrame([])

    def get_trade_candle(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        trade_data: TradeData,
    ) -> dict | None:
        """Return a trade candle when this slice can use one."""
        return None

    def can_aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        *,
        max_gap: timedelta = timedelta(0),
    ) -> bool:
        """Whether this trade-data slice should be processed."""
        return True

    def aggregate(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data_frame: DataFrame,
        cache_data: dict | None = None,
        trade_candle: dict | None = None,
    ) -> tuple[list, dict | None]:
        """Aggregate trade data into completed candles and cache state."""
        raise NotImplementedError

    def _preprocess_data(self, data_frame: DataFrame, cache_data: dict) -> DataFrame:
        """Preprocess data before iteration. Override in mixins."""
        return data_frame

    def _aggregate_candle(
        self, df: DataFrame, timestamp: datetime | None = None
    ) -> dict:
        """Aggregate one candle payload from a trade slice."""
        return aggregate_candle(
            df,
            timestamp=timestamp,
            min_volume_exponent=self.json_data.get("min_volume_exponent"),
            min_notional_exponent=self.json_data.get("min_notional_exponent"),
            volume_brackets=self.json_data.get("volume_brackets"),
        )

    def _merge_cache(self, prev: dict, curr: dict) -> dict:
        """Hook for merging cached candle state into a finished candle."""
        return merge_cache(prev, curr)

    def _get_next_cache(
        self,
        df: DataFrame,
        cache_data: dict,
        timestamp: datetime | None = None,
    ) -> dict:
        """Hook for building the next incomplete-cache payload."""
        return get_next_cache(
            df,
            cache_data,
            timestamp=timestamp,
            min_volume_exponent=self.json_data.get("min_volume_exponent"),
            min_notional_exponent=self.json_data.get("min_notional_exponent"),
            volume_brackets=self.json_data.get("volume_brackets"),
        )

    def write_cache(
        self,
        timestamp_from: datetime,
        timestamp_to: datetime,
        data: dict | None = None,
        data_frame: DataFrame | None = None,
    ) -> None:
        """Replace cache rows in the requested window."""
        with transaction.atomic():
            queryset = CandleCache.objects.filter(
                candle=self, timestamp__gte=timestamp_from, timestamp__lt=timestamp_to
            )
            queryset.delete()
            span_minutes = int((timestamp_to - timestamp_from).total_seconds() / 60)
            CandleCache.objects.create(
                candle=self,
                timestamp=timestamp_from,
                frequency=span_minutes,
                json_data=data,
            )

    def write_data(
        self, timestamp_from: datetime, timestamp_to: datetime, json_data: list[dict]
    ) -> None:
        """Append stateful candle rows produced from the current slice."""
        data = []
        for j in json_data:
            data.append(CandleData.objects.from_data(self, j))
        CandleData.objects.bulk_create(data)

    def get_candle_data(
        self,
        timestamp_from: datetime | None = None,
        timestamp_to: datetime | None = None,
        is_complete: bool = True,
    ) -> Iterator[dict]:
        """Yield stored candle rows as plain dicts."""
        queryset = CandleData.objects.filter(candle=self)
        if timestamp_from is not None:
            queryset = queryset.filter(timestamp__gte=timestamp_from)
        if timestamp_to is not None:
            queryset = queryset.filter(timestamp__lt=timestamp_to)
        queryset = queryset.order_by("timestamp", "id")

        for obj in queryset.iterator(chunk_size=10000):
            payload = {}
            for field_name in CandleData.DATA_FIELDS:
                value = getattr(obj, field_name)
                if field_name == "incomplete":
                    if value:
                        payload[field_name] = True
                    continue
                if value is not None:
                    payload[field_name] = value
            if obj.extra_data:
                payload.update(obj.extra_data)
            yield {
                "timestamp": obj.timestamp,
                **payload,
            }

    def process_data_frame(self, df: DataFrame) -> DataFrame:
        """Convert Decimal-valued columns to floats."""
        if df.empty:
            return df
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(
                    lambda x: float(x) if isinstance(x, Decimal) else x
                )
        return df

    class Meta:
        db_table = "quant_tick_candle"
        verbose_name = _("candle")
        verbose_name_plural = _("candles")


class CandleCache(models.Model):
    """Cached incomplete candle state keyed by covered minutes."""

    candle = models.ForeignKey(
        "quant_tick.Candle", related_name="data", on_delete=models.CASCADE
    )
    timestamp = models.DateTimeField(_("timestamp"), db_index=True)
    frequency = models.PositiveIntegerField(_("frequency"), db_index=True)
    json_data = JSONField(_("json data"), default=dict)

    class Meta:
        db_table = "quant_tick_candle_cache"
        ordering = ("timestamp",)
        verbose_name = verbose_name_plural = _("candle cache")


class CandleDataManager(models.Manager):
    """Manager for constructing candle rows from aggregated data."""

    def from_data(self, candle: Candle, data: dict) -> "CandleData":
        """Build one CandleData row from aggregated candle output."""
        remaining = dict(data)
        kwargs = {
            "candle": candle,
            "timestamp": to_utc_datetime(remaining.pop("timestamp")),
            "extra_data": {},
        }
        for key in list(remaining):
            field_name = camel_to_snake(key)
            if field_name in self.model.DATA_FIELDS:
                kwargs[field_name] = remaining.pop(key)
        if remaining:
            kwargs["extra_data"] = remaining
        return self.model(**kwargs)


class CandleData(models.Model):
    """Stored aggregated candle row."""

    DATA_FIELDS = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "buy_volume",
        "notional",
        "buy_notional",
        "ticks",
        "buy_ticks",
        "realized_variance",
        "incomplete",
    )

    candle = models.ForeignKey(
        "quant_tick.Candle", on_delete=models.CASCADE, verbose_name=_("candle")
    )
    timestamp = models.DateTimeField(_("timestamp"), db_index=True)
    open = BigDecimalField(_("open"), null=True, blank=True)
    high = BigDecimalField(_("high"), null=True, blank=True)
    low = BigDecimalField(_("low"), null=True, blank=True)
    close = BigDecimalField(_("close"), null=True, blank=True)
    volume = BigDecimalField(_("volume"))
    buy_volume = BigDecimalField(_("buy volume"))
    notional = BigDecimalField(_("notional"))
    buy_notional = BigDecimalField(_("buy notional"))
    ticks = models.PositiveIntegerField(_("ticks"))
    buy_ticks = models.PositiveIntegerField(_("buy ticks"))
    realized_variance = BigDecimalField(
        _("realized variance"),
    )
    incomplete = models.BooleanField(_("incomplete"), default=False)
    extra_data = JSONField(_("extra data"), default=dict)
    objects = CandleDataManager()

    class Meta:
        db_table = "quant_tick_candle_data"
        ordering = ("timestamp", "id")
        verbose_name = verbose_name_plural = _("candle data")
