import re
from collections.abc import Generator
from datetime import UTC, date, datetime, time
from datetime import tzinfo as datetime_tzinfo
from itertools import pairwise

import pandas as pd
from pandas import Timestamp


def parse_datetime(value: str, unit: str = "ns") -> datetime:
    """Parse as UTC, preserving the instant and nanosecond precision."""
    return pd.to_datetime(value, unit=unit, utc=True)


def to_pydatetime(timestamp: Timestamp) -> datetime:
    return parse_datetime(timestamp).replace(nanosecond=0).to_pydatetime()


def to_utc_datetime(value: object) -> datetime:
    """Normalize pandas/native timestamp values to UTC datetime."""
    return to_pydatetime(pd.Timestamp(value))


def get_current_time(tzinfo: datetime_tzinfo = UTC) -> datetime:
    return datetime.now(tz=tzinfo)


def get_min_time(timestamp: datetime, value: str) -> datetime:
    """Floor a timestamp to the requested interval."""
    match = re.match(r"\d+(\w+)", value)
    step = match.group(1)
    ts = parse_datetime(timestamp).floor(f"1{step}")
    return to_pydatetime(ts)


def get_next_time(timestamp: datetime, value: str) -> datetime:
    return get_min_time(timestamp, value=value) + pd.Timedelta(value)


def get_previous_time(timestamp: datetime, value: str) -> datetime:
    return get_min_time(timestamp, value=value) - pd.Timedelta(value)


def has_timestamps(
    timestamp_from: datetime, timestamp_to: datetime, existing: list[datetime]
) -> bool:
    timestamp_from = parse_datetime(timestamp_from)
    timestamp_to = parse_datetime(timestamp_to)
    if timestamp_from >= timestamp_to:
        return True
    timestamps = (
        pd.DatetimeIndex(pd.to_datetime(existing, utc=True))
        .as_unit("ns")
        .unique()
        .sort_values()
    )
    if timestamps.empty:
        return False
    start = timestamps.searchsorted(timestamp_from, side="right") - 1
    if start < 0:
        return False
    timestamps = timestamps[start : timestamps.searchsorted(timestamp_to)]
    minute = pd.Timedelta(minutes=1)
    return bool(
        len(timestamps)
        and timestamps[-1] + minute >= timestamp_to
        and (timestamps[1:] - timestamps[:-1] <= minute).all()
    )


def get_overlapping_opens(opening, closing, frequency):
    """Yield aligned bucket opens overlapping an exclusive native interval."""
    duration = frequency * 60_000_000_000
    start = pd.Timestamp(opening).value // duration * duration
    return (
        pd.Timestamp(value, tz="UTC")
        for value in range(start, pd.Timestamp(closing).value, duration)
    )


def timestamp_to_inclusive(
    timestamp_from: datetime, timestamp_to: datetime, value: str = "1min"
) -> datetime:
    """Reduce timestamp_to by value, in case results are inclusive."""
    ts_to = timestamp_to - pd.Timedelta(value)
    if timestamp_from <= ts_to:
        return ts_to
    else:
        return timestamp_to


def parse_fixed_resolution_minutes(value: str | int | None) -> int:
    """Parse a fixed-length resolution into whole minutes."""
    if value is None:
        return 1
    if isinstance(value, int):
        minutes = value
    else:
        raw = str(value).strip()
        if not raw:
            raise ValueError("resolution must not be blank")
        if raw[-1].isalpha():
            amount = int(raw[:-1])
            unit = raw[-1]
            if unit == "m":
                minutes = amount
            elif unit in {"h", "H"}:
                minutes = amount * 60
            elif unit in {"d", "D"}:
                minutes = amount * 1440
            elif unit in {"w", "W"}:
                minutes = amount * 10080
            elif unit == "M":
                raise ValueError("month resolutions are not fixed-length")
            else:
                raise ValueError(f"unsupported resolution unit: {unit}")
        else:
            minutes = int(raw)
    if minutes <= 0:
        raise ValueError("resolution must be positive minutes")
    return minutes


def get_interval_offset(value: str | int) -> pd.DateOffset | pd.Timedelta:
    """Get a pandas offset for a candle interval."""
    if isinstance(value, int):
        return pd.Timedelta(f"{value}min")
    raw = str(value).strip()
    if not raw:
        raise ValueError("interval must not be blank")
    if raw[-1].isalpha():
        amount = int(raw[:-1])
        unit = raw[-1]
    else:
        amount = int(raw)
        unit = "m"
    if unit == "s":
        return pd.Timedelta(seconds=amount)
    if unit == "m":
        return pd.Timedelta(minutes=amount)
    if unit in {"h", "H"}:
        return pd.Timedelta(hours=amount)
    if unit in {"d", "D"}:
        return pd.Timedelta(days=amount)
    if unit in {"w", "W"}:
        return pd.Timedelta(weeks=amount)
    if unit == "M":
        return pd.DateOffset(months=amount)
    raise ValueError(f"unsupported interval: {value}")


def get_interval_inclusive_end(
    timestamp_from: datetime,
    timestamp_to: datetime,
    value: str | int,
) -> datetime:
    """Reduce timestamp_to by one interval for inclusive candle APIs."""
    ts_to = (pd.Timestamp(timestamp_to) - get_interval_offset(value)).to_pydatetime()
    return ts_to if timestamp_from <= ts_to else timestamp_to


def get_complete_interval_end(
    timestamp_to: datetime, value: str | int, *, offset_minutes: int = 0
) -> datetime:
    """Floor the end on a fixed grid, with an optional offset from the Unix epoch."""
    minutes = parse_fixed_resolution_minutes(value)
    offset = pd.Timedelta(minutes=offset_minutes)
    return to_pydatetime(
        (parse_datetime(timestamp_to) - offset).floor(f"{minutes}min") + offset
    )


def get_interval_limit(
    timestamp_from: datetime,
    timestamp_to: datetime,
    value: str | int,
    max_results: int,
) -> int:
    """Count how many interval buckets fit in the requested range."""
    current = pd.Timestamp(timestamp_from)
    end = pd.Timestamp(timestamp_to)
    offset = get_interval_offset(value)
    limit = 0
    while current <= end and limit < max_results:
        limit += 1
        current = current + offset
    return limit


def parse_period_from_to(
    date_from: str | None = None,
    time_from: str | None = None,
    date_to: str | None = None,
    time_to: str | None = None,
) -> tuple[datetime]:
    """Parse period from/to command line arguments."""
    now = get_current_time()
    today = now.date()
    tomorrow = today + pd.Timedelta("1d")
    # timestamp_from
    date_from = date.fromisoformat(date_from) if date_from else date(2009, 1, 3)
    time_from = time.fromisoformat(time_from) if time_from else time.min
    # timestamp_to
    if date_to:
        date_to = date.fromisoformat(date_to)
    elif time_to:
        date_to = now.date()
    else:
        date_to = tomorrow
    time_to = time.fromisoformat(time_to) if time_to else time.min
    # UTC, please.
    timestamp_from = to_utc_datetime(datetime.combine(date_from, time_from))
    timestamp_to = to_utc_datetime(datetime.combine(date_to, time_to))
    # Sane defaults.
    timestamp_to = get_min_time(now, "1min") if timestamp_to >= now else timestamp_to
    timestamp_from = min(timestamp_from, timestamp_to)
    return timestamp_from, timestamp_to


def get_range(
    timestamp_from: datetime, timestamp_to: datetime, value: str = "1min"
) -> list[datetime]:
    """Get timestamps in range, step by value."""
    ts_from_rounded = get_min_time(timestamp_from, value)
    ts_to_rounded = get_next_time(timestamp_to, value)
    return [
        to_pydatetime(timestamp)
        for timestamp in pd.date_range(ts_from_rounded, ts_to_rounded, freq=value)
        if timestamp >= ts_from_rounded and timestamp <= timestamp_to
    ]


def get_existing(values: list) -> list[datetime]:
    """Expand stored timestamp/frequency rows into minute timestamps."""
    result = []  # List of 1m timestamps.
    for item in values:
        timestamp = item["timestamp"]
        frequency = item["frequency"]
        if frequency == 1:
            result.append(timestamp)
        else:
            result.extend(pd.date_range(timestamp, periods=frequency, freq="min"))
    return sorted(result)


def get_missing(
    timestamp_from: datetime, timestamp_to: datetime, existing: list[datetime]
) -> list[datetime]:
    existing = set(existing)
    return [
        timestamp
        for timestamp in get_range(timestamp_from, timestamp_to)
        if timestamp not in existing
        # Get missing result is assumed to not be inclusive.
        # However, result from get_range is.
        and timestamp != timestamp_to
    ]


def iter_window(
    timestamp_from: datetime,
    timestamp_to: datetime,
    value: str = "1min",
    reverse: bool = False,
) -> Generator[tuple[datetime, datetime], None, None]:
    """Iterate adjacent timestamp windows at the requested step."""
    values = get_range(timestamp_from, timestamp_to, value)
    return iter_timestamps(values, reverse=reverse)


def iter_chunks(
    timestamp_from: datetime,
    timestamp_to: datetime,
    value: str | pd.Timedelta = "1d",
    reverse: bool = False,
) -> Generator[tuple[datetime, datetime], None, None]:
    """Iterate exact-size time chunks without rounding to interval boundaries."""
    step = pd.Timedelta(value)
    if step <= pd.Timedelta(0):
        raise ValueError("window value must be positive")

    start = pd.Timestamp(timestamp_from)
    end = pd.Timestamp(timestamp_to)
    if end <= start:
        return

    if reverse:
        cursor = end
        while start < cursor:
            next_cursor = max(start, cursor - step)
            yield to_pydatetime(next_cursor), to_pydatetime(cursor)
            cursor = next_cursor
    else:
        cursor = start
        while cursor < end:
            next_cursor = min(end, cursor + step)
            yield to_pydatetime(cursor), to_pydatetime(next_cursor)
            cursor = next_cursor


def iter_timestamps(
    values: list[datetime], reverse: bool = False
) -> Generator[tuple[datetime, datetime], None, None]:
    """Iter tuples of timestamps, optionally reversed."""
    if reverse:
        values.reverse()
    for start_time, end_time in pairwise(values):
        if reverse:
            yield end_time, start_time
        else:
            yield start_time, end_time


def iter_once(
    timestamp_from: datetime, timestamp_to: datetime
) -> Generator[tuple[datetime, datetime], None, None]:
    yield get_min_time(timestamp_from, "1d"), get_next_time(timestamp_to, "1d")


def iter_timeframe(
    timestamp_from: datetime,
    timestamp_to: datetime,
    value: str = "1d",
    reverse: bool = False,
) -> Generator[tuple[datetime, datetime], None, None]:
    """Split at interval boundaries, retaining both partial edges."""
    values = get_range(timestamp_from, timestamp_to, value)
    if len(values) < 2:
        yield timestamp_from, timestamp_to
        return
    values[0] = timestamp_from
    if values[-1] != timestamp_to:
        values.append(timestamp_to)
    yield from iter_timestamps(values, reverse=reverse)


def iter_missing(
    timestamp_from: datetime,
    timestamp_to: datetime,
    existing: list[datetime],
    reverse: bool = False,
    value: str | pd.Timedelta = "1min",
    timestamps: list[datetime] | None = None,
) -> Generator[tuple[datetime, datetime], None, None]:
    """Iter missing windows for the requested interval."""
    step = pd.Timedelta(value)
    existing = set(existing)
    if timestamps is None:
        if isinstance(value, str):
            timestamps = get_range(timestamp_from, timestamp_to, value)
        else:
            timestamps = [
                to_pydatetime(timestamp)
                for timestamp in pd.date_range(timestamp_from, timestamp_to, freq=step)
            ]
    timestamps = sorted(
        timestamp
        for timestamp in timestamps
        if timestamp_from <= timestamp < timestamp_to
    )
    values = [
        (
            timestamp,
            min(timestamp_to, to_pydatetime(pd.Timestamp(timestamp) + step)),
        )
        for timestamp in timestamps
        if timestamp not in existing
    ]
    merged = []
    for ts_from, ts_to in values:
        if merged and merged[-1][1] == ts_from:
            merged[-1] = merged[-1][0], ts_to
        else:
            merged.append((ts_from, ts_to))
    if reverse:
        merged.reverse()
    return merged
