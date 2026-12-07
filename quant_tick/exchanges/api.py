from collections.abc import Callable
from datetime import datetime, timedelta

from django.db import transaction
from django.db.models import Q
from pandas import DataFrame

from quant_tick.constants import Exchange, SymbolType, TradeDataRetry
from quant_tick.lib import (
    get_complete_interval_end,
    iter_chunks,
    parse_datetime,
    parse_fixed_resolution_minutes,
)
from quant_tick.models import ExchangeCandleData, FundingData, Symbol, TradeData
from quant_tick.models.exchange_candles import native_close_after

from .binance import binance_candles, binance_trades
from .binance_futures import (
    binance_futures_candles,
    binance_futures_funding,
    binance_futures_trades,
)
from .binance_futures.funding import (
    BinanceFuturesFunding,
    get_binance_futures_funding_interval,
)
from .bitfinex import bitfinex_candles, bitfinex_funding, bitfinex_trades
from .bitfinex.candles import BITFINEX_TIME_FRAMES_BY_MINUTES
from .bitfinex.funding import BitfinexFunding
from .bybit import bybit_candles, bybit_funding, bybit_trades
from .bybit.candles import get_bybit_category
from .bybit.constants import CANDLE_RESOLUTIONS_BY_MINUTES as BYBIT_CANDLE_RESOLUTIONS
from .bybit.funding import BybitFunding, get_bybit_funding_interval
from .coinbase import coinbase_candles, coinbase_trades
from .coinbase.candles import COINBASE_GRANULARITY_BY_MINUTES
from .deribit import deribit_candles, deribit_funding, deribit_trades
from .deribit.constants import (
    CANDLE_RESOLUTIONS_BY_MINUTES as DERIBIT_CANDLE_RESOLUTIONS,
)
from .deribit.funding import DeribitFunding
from .funding import ExchangeFunding
from .hyperliquid import (
    hyperliquid_candles,
    hyperliquid_funding,
    hyperliquid_trades,
)
from .hyperliquid.candles import hyperliquid_candle_end
from .hyperliquid.funding import HyperliquidFunding
from .phoenix import phoenix_candles, phoenix_funding, phoenix_trades
from .phoenix.constants import (
    CANDLE_RESOLUTIONS_BY_MINUTES as PHOENIX_CANDLE_RESOLUTIONS,
)
from .phoenix.funding import PhoenixFunding

BYBIT_EXCHANGES = {
    Exchange.BYBIT,
    Exchange.BYBIT_LINEAR,
    Exchange.BYBIT_INVERSE,
}
BYBIT_DERIVATIVE_EXCHANGES = {
    Exchange.BYBIT_LINEAR,
    Exchange.BYBIT_INVERSE,
}
NATIVE_CANDLE_RESOLUTIONS = {
    Exchange.BITFINEX: BITFINEX_TIME_FRAMES_BY_MINUTES,
    Exchange.COINBASE: COINBASE_GRANULARITY_BY_MINUTES,
    Exchange.DERIBIT: DERIBIT_CANDLE_RESOLUTIONS,
    Exchange.PHOENIX: PHOENIX_CANDLE_RESOLUTIONS,
    **{exchange: BYBIT_CANDLE_RESOLUTIONS for exchange in BYBIT_EXCHANGES},
}

TRADE_SUPPORTED_EXCHANGES = frozenset(
    {
        Exchange.BINANCE,
        Exchange.BINANCE_FUTURES,
        Exchange.BITFINEX,
        *BYBIT_EXCHANGES,
        Exchange.COINBASE,
        Exchange.DERIBIT,
        Exchange.HYPERLIQUID,
        Exchange.PHOENIX,
    }
)
EXCHANGE_CANDLE_SUPPORTED_EXCHANGES = TRADE_SUPPORTED_EXCHANGES
FUNDING_SUPPORTED_EXCHANGES = frozenset(
    {
        Exchange.BINANCE_FUTURES,
        Exchange.BITFINEX,
        *BYBIT_DERIVATIVE_EXCHANGES,
        Exchange.DERIBIT,
        Exchange.HYPERLIQUID,
        Exchange.PHOENIX,
    }
)

FUNDING_FETCH_WINDOW = timedelta(days=90)
FUNDING_CHUNKED_EXCHANGES = {
    Exchange.BINANCE_FUTURES,
    Exchange.BITFINEX,
    Exchange.BYBIT_LINEAR,
    Exchange.BYBIT_INVERSE,
    Exchange.DERIBIT,
    Exchange.HYPERLIQUID,
    Exchange.PHOENIX,
}
FUNDING_MODEL = {
    Exchange.BINANCE_FUTURES: BinanceFuturesFunding,
    Exchange.BITFINEX: BitfinexFunding,
    Exchange.BYBIT_LINEAR: BybitFunding,
    Exchange.BYBIT_INVERSE: BybitFunding,
    Exchange.DERIBIT: DeribitFunding,
    Exchange.HYPERLIQUID: HyperliquidFunding,
    Exchange.PHOENIX: PhoenixFunding,
}


def get_binance_symbol_type(symbol: Symbol) -> str:
    expected = (
        SymbolType.PERPETUAL
        if symbol.exchange == Exchange.BINANCE_FUTURES
        else SymbolType.SPOT
    )
    if symbol.symbol_type == expected:
        return expected
    if symbol.exchange == Exchange.BINANCE_FUTURES:
        raise ValueError("binance-futures must be perpetuals.")
    raise ValueError("binance symbols must be spot.")


def get_bybit_symbol_type(symbol: Symbol) -> str:
    category = get_bybit_category(symbol.exchange)
    expected = SymbolType.SPOT if category == "spot" else SymbolType.PERPETUAL
    if symbol.symbol_type != expected:
        raise ValueError(f"{symbol.exchange} must be {expected}.")
    return expected


def require_phoenix_perpetual(symbol: Symbol) -> None:
    if symbol.symbol_type != SymbolType.PERPETUAL:
        raise ValueError("Phoenix requires a perpetual symbol.")


def require_market_type(symbol: Symbol, expected: str) -> None:
    if symbol.symbol_type != expected:
        raise ValueError(f"{symbol.exchange} {symbol.api_symbol} requires {expected}.")


def api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    retry: TradeDataRetry = False,
    verbose: bool = False,
    *,
    assert_lease_owned: Callable[[], None] | None = None,
) -> None:
    """Fetch exchange trades and persist them."""

    def on_data_frame(
        symbol: Symbol,
        timestamp_from: datetime,
        timestamp_to: datetime,
        trades: DataFrame,
        candles: DataFrame,
        *,
        raw_trades: DataFrame | None = None,
        aggregated_trades: DataFrame | None = None,
        filtered_trades: DataFrame | None = None,
    ) -> DataFrame:
        """Write one trade slice."""
        if raw_trades is None and aggregated_trades is None and filtered_trades is None:
            raw_trades = trades
        TradeData.write(
            symbol,
            timestamp_from,
            timestamp_to,
            candles,
            raw_trades=raw_trades,
            aggregated_trades=aggregated_trades,
            filtered_trades=filtered_trades,
            assert_lease_owned=assert_lease_owned,
        )

    trades_api(
        symbol=symbol,
        timestamp_from=timestamp_from,
        timestamp_to=timestamp_to,
        on_data_frame=on_data_frame,
        retry=retry,
        verbose=verbose,
    )


def trades_api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    on_data_frame: Callable,
    retry: TradeDataRetry = False,
    verbose: bool = False,
) -> None:
    """Dispatch trade fetching to the exchange-specific adapter."""
    timestamp_range = symbol.clamp_timestamp_range(timestamp_from, timestamp_to)
    if timestamp_range is None:
        return
    timestamp_from, timestamp_to = timestamp_range
    exchange = symbol.exchange
    if exchange not in TRADE_SUPPORTED_EXCHANGES:
        raise NotImplementedError(
            f"Trade collection is not implemented for {exchange}."
        )
    kwargs = {
        "timestamp_from": timestamp_from,
        "timestamp_to": timestamp_to,
        "on_data_frame": on_data_frame,
        "retry": retry,
        "verbose": verbose,
    }
    if exchange == Exchange.BINANCE:
        get_binance_symbol_type(symbol)
        binance_trades(symbol, **kwargs)
    elif exchange == Exchange.BINANCE_FUTURES:
        get_binance_symbol_type(symbol)
        binance_futures_trades(symbol, **kwargs)
    elif exchange == Exchange.BITFINEX:
        bitfinex_trades(symbol, **kwargs)
    elif exchange in BYBIT_EXCHANGES:
        get_bybit_symbol_type(symbol)
        bybit_trades(symbol, **kwargs)
    elif exchange == Exchange.COINBASE:
        coinbase_trades(symbol, **kwargs)
    elif exchange == Exchange.DERIBIT:
        deribit_trades(symbol, **kwargs)
    elif exchange == Exchange.HYPERLIQUID:
        hyperliquid_trades(symbol, **kwargs)
    elif exchange == Exchange.PHOENIX:
        require_phoenix_perpetual(symbol)
        phoenix_trades(symbol, **kwargs)


def candles_api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    resolution: str | int | None = None,
) -> DataFrame:
    """Dispatch candle fetching with UTC bounds for elapsed-time comparisons."""
    exchange = symbol.exchange
    if exchange not in EXCHANGE_CANDLE_SUPPORTED_EXCHANGES:
        raise NotImplementedError(
            f"Exchange candle collection is not implemented for {exchange}."
        )
    api_symbol = symbol.api_symbol
    kwargs = {
        "timestamp_from": parse_datetime(timestamp_from),
        "timestamp_to": parse_datetime(timestamp_to),
    }
    if resolution is not None:
        kwargs["resolution"] = resolution
    if exchange == Exchange.BINANCE:
        get_binance_symbol_type(symbol)
        candles = binance_candles(api_symbol, **kwargs)
    elif exchange == Exchange.BINANCE_FUTURES:
        get_binance_symbol_type(symbol)
        candles = binance_futures_candles(api_symbol, **kwargs)
    elif exchange == Exchange.BITFINEX:
        candles = bitfinex_candles(api_symbol, **kwargs)
    elif exchange in BYBIT_EXCHANGES:
        get_bybit_symbol_type(symbol)
        candles = bybit_candles(
            api_symbol,
            category=get_bybit_category(exchange),
            **kwargs,
        )
    elif exchange == Exchange.COINBASE:
        candles = coinbase_candles(api_symbol, **kwargs)
    elif exchange == Exchange.DERIBIT:
        candles = deribit_candles(api_symbol, **kwargs)
    elif exchange == Exchange.HYPERLIQUID:
        candles = hyperliquid_candles(
            api_symbol,
            **kwargs,
        )
    elif exchange == Exchange.PHOENIX:
        require_phoenix_perpetual(symbol)
        candles = phoenix_candles(api_symbol, **kwargs)
    else:
        raise NotImplementedError
    return candles


def _funding_api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
) -> DataFrame:
    exchange = symbol.exchange
    if exchange == Exchange.BINANCE_FUTURES:
        return binance_futures_funding(
            symbol.api_symbol,
            timestamp_from,
            timestamp_to,
            funding_interval=getattr(symbol, "funding_interval", "") or None,
        )
    if exchange == Exchange.BITFINEX:
        return bitfinex_funding(symbol.api_symbol, timestamp_from, timestamp_to)
    if exchange in BYBIT_DERIVATIVE_EXCHANGES:
        return bybit_funding(
            symbol.api_symbol,
            timestamp_from,
            timestamp_to,
            category=get_bybit_category(exchange),
            funding_interval=getattr(symbol, "funding_interval", "") or None,
        )
    if exchange == Exchange.DERIBIT:
        return deribit_funding(symbol.api_symbol, timestamp_from, timestamp_to)
    if exchange == Exchange.HYPERLIQUID:
        return hyperliquid_funding(symbol.api_symbol, timestamp_from, timestamp_to)
    if exchange == Exchange.PHOENIX:
        return phoenix_funding(symbol.api_symbol, timestamp_from, timestamp_to)
    raise NotImplementedError(f"Funding is not implemented for {exchange}.")


def funding_api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
) -> DataFrame:
    """Dispatch funding fetching to the exchange-specific adapter."""
    if symbol.symbol_type != SymbolType.PERPETUAL:
        raise ValueError("Funding is only available for perpetual symbols.")
    timestamp_range = symbol.clamp_timestamp_range(timestamp_from, timestamp_to)
    if timestamp_range is None:
        return DataFrame(columns=["timestamp"]).set_index("timestamp")
    refresh_funding_interval(symbol)
    return _funding_api(symbol, *timestamp_range)


def get_funding_model(symbol: Symbol) -> type[ExchangeFunding]:
    try:
        return FUNDING_MODEL[symbol.exchange]
    except KeyError as exc:
        raise NotImplementedError(
            f"Funding is not implemented for {symbol.exchange}."
        ) from exc


def refresh_funding_interval(
    symbol: Symbol,
    assert_lease_owned: Callable[[], None] | None = None,
) -> timedelta | None:
    if symbol.exchange == Exchange.BINANCE_FUTURES:
        interval = get_binance_futures_funding_interval(symbol.api_symbol)
    elif symbol.exchange in BYBIT_DERIVATIVE_EXCHANGES:
        interval = get_bybit_funding_interval(
            symbol.api_symbol,
            category=get_bybit_category(symbol.exchange),
        )
    else:
        adapter_interval = get_funding_model(symbol).interval
        if adapter_interval is None:
            raise ValueError(f"Funding interval is unavailable for {symbol}.")
        interval = adapter_interval.to_pytimedelta()

    with transaction.atomic():
        if assert_lease_owned is not None:
            assert_lease_owned()
        # Metadata may arrive after another collector established the schedule.
        saved = (
            Symbol.objects.select_for_update()
            .only("funding_interval")
            .get(pk=symbol.pk)
        )
        previous = saved.funding_interval
        if previous is not None and previous != interval:
            raise ValueError(
                f"Funding interval changed for {symbol}: "
                f"stored={previous}, venue={interval}. "
                "Automatic schedule transitions are not supported."
            )
        if previous is None:
            saved.funding_interval = interval
            saved.save(update_fields=["funding_interval"])
        symbol.funding_interval = interval
    return interval


def iter_funding_windows(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
):
    if symbol.exchange not in FUNDING_CHUNKED_EXCHANGES:
        yield timestamp_from, timestamp_to
        return
    yield from iter_chunks(
        timestamp_from,
        timestamp_to,
        value=FUNDING_FETCH_WINDOW,
        reverse=True,
    )


def get_missing_funding_windows(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
) -> tuple[list[tuple[datetime, datetime]], bool]:
    funding_model = get_funding_model(symbol)
    existing = set(
        FundingData.objects.in_range(symbol, timestamp_from, timestamp_to)
        .order_by("timestamp")
        .values_list("timestamp", flat=True)
    )
    has_existing = bool(existing)
    windows = funding_model.missing_windows(
        timestamp_from,
        timestamp_to,
        existing,
        interval=symbol.funding_interval or None,
    )
    return windows, has_existing


def funding(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    retry: bool = False,
    *,
    assert_lease_owned: Callable[[], None] | None = None,
) -> None:
    """Fetch exchange funding and persist FundingData rows."""
    timestamp_range = symbol.clamp_timestamp_range(timestamp_from, timestamp_to)
    if timestamp_range is None:
        return
    refresh_funding_interval(
        symbol,
        assert_lease_owned=assert_lease_owned,
    )
    timestamp_from, timestamp_to = timestamp_range
    for ts_from, ts_to in iter_funding_windows(symbol, timestamp_from, timestamp_to):
        windows = [(ts_from, ts_to)]
        has_existing = False
        if not retry:
            windows, has_existing = get_missing_funding_windows(
                symbol,
                ts_from,
                ts_to,
            )

        for fetch_timestamp_from, fetch_timestamp_to in windows:
            data_frame = _funding_api(symbol, fetch_timestamp_from, fetch_timestamp_to)
            FundingData.write(
                symbol,
                fetch_timestamp_from,
                fetch_timestamp_to,
                data_frame,
                assert_lease_owned=assert_lease_owned,
            )
            if not retry and data_frame.empty and not has_existing:
                return


def exchange_candles_api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    resolution: str | int | None = None,
) -> DataFrame:
    """Fetch direct exchange candles without writing trade-derived CandleData."""
    resolution = resolution or symbol.exchange_candle_resolution
    if not resolution:
        raise ValueError("Exchange candle resolution is required.")
    timestamp_range = symbol.clamp_timestamp_range(timestamp_from, timestamp_to)
    if timestamp_range is None:
        return DataFrame(columns=["timestamp"]).set_index("timestamp")
    timestamp_from, timestamp_to = timestamp_range
    return candles_api(
        symbol,
        timestamp_from,
        timestamp_to,
        resolution=resolution,
    )


def exchange_candles(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    resolution: str | int | None = None,
    retry: bool = False,
    *,
    assert_lease_owned: Callable[[], None] | None = None,
) -> None:
    """Fetch missing or requested candles and replace only completed observations.

    Gap planning follows completed native intervals at minute precision, with one
    interval of context on either side to include shifted opens and their closes.
    An unfinished observation bounds gaps but cannot cover a missing closed bar.
    Fetch context includes the actual native opening behind a rounded boundary.
    Successful reads record inspected edges on returned candles; this avoids
    repeating clipped edge reads without treating interior holes as covered.
    Newly requested prefixes and interior gaps need not follow a fixed time grid.
    Gap reads only update returned observations. Explicit retries replace their
    covered window, respecting each native candle's own closing boundary.
    A Hyperliquid fallback with a known unfinished native replacement is refreshed
    once that native close is included. Fetch markers stop at provider coverage.
    DQT-resampled intervals use their fixed grid and exclude unfinished buckets.
    """
    resolution = resolution or symbol.exchange_candle_resolution
    if not resolution:
        raise ValueError("Exchange candle resolution is required.")
    frequency = parse_fixed_resolution_minutes(resolution)
    timestamp_range = symbol.clamp_timestamp_range(timestamp_from, timestamp_to)
    if timestamp_range is None:
        return
    timestamp_from, timestamp_to = timestamp_range
    interval = timedelta(minutes=frequency)
    if symbol.exchange == Exchange.HYPERLIQUID:
        timestamp_to = hyperliquid_candle_end(timestamp_to)
    if not retry and frequency not in NATIVE_CANDLE_RESOLUTIONS.get(
        symbol.exchange, (frequency,)
    ):
        start = get_complete_interval_end(timestamp_from, frequency)
        timestamp_from = start + interval if start < timestamp_from else start
        timestamp_to = get_complete_interval_end(timestamp_to, frequency)
    if timestamp_to <= timestamp_from:
        return
    windows = [(timestamp_from, timestamp_to)]
    if not retry:
        nearby = Q(timestamp__gte=timestamp_from - interval)
        if symbol.exchange == Exchange.HYPERLIQUID:
            nearby |= native_close_after(timestamp_from)
        existing = list(
            ExchangeCandleData.objects.filter(
                nearby,
                symbol=symbol,
                frequency=frequency,
                timestamp__lt=timestamp_to,
            ).values_list(
                "timestamp",
                "json_data___fetched_from",
                "json_data___fetched_until",
                "json_data___native_pending_until",
                "json_data___native_close",
            )
        )
        # Plan coverage at the API's minute resolution, retaining native timestamps
        # in storage. Seconds of timing variation must not hide a completed next
        # interval or create a perpetual hole in an already collected series.
        gaps = []
        context_from = timestamp_from
        covered_until = timestamp_from
        last_opening = None
        latest_opening = timestamp_to - interval
        inspected = [
            (parse_datetime(lower), parse_datetime(upper) - interval)
            for _, lower, upper, _, _ in existing
            if lower and upper
        ]
        next_opening = None
        native_openings = {}
        for timestamp, _, _, pending_native, native_close in sorted(existing):
            closing = (
                parse_datetime(native_close) if native_close else timestamp + interval
            )
            opening = (timestamp + timedelta(seconds=30)).replace(
                second=0, microsecond=0
            )
            native_openings.setdefault(opening, timestamp)
            if timestamp.replace(second=0, microsecond=0) <= covered_until < opening:
                covered_until = opening
            if (
                opening > covered_until
                and get_complete_interval_end(covered_until, frequency)
                <= latest_opening
                and not (
                    last_opening is None
                    and any(
                        lower <= covered_until and upper >= min(opening, latest_opening)
                        for lower, upper in inspected
                    )
                )
            ):
                gaps.append(
                    (
                        min(covered_until, latest_opening),
                        min(opening + interval, timestamp_to),
                    )
                )
            if closing > timestamp_to:
                if next_opening is None:
                    next_opening = opening
                continue
            if pending_native and parse_datetime(pending_native) <= timestamp_to:
                gaps.append((timestamp, parse_datetime(pending_native)))
                context_from = min(context_from, timestamp)
            last_opening = opening
            # An early native close still accounts for this interval's opening.
            covered_until = max(
                covered_until,
                opening + interval,
                (closing + timedelta(seconds=30)).replace(second=0, microsecond=0)
                if native_close
                else opening + interval,
            )
        inspected_until = max(timestamp_from, last_opening or timestamp_from)
        tail_inspected = last_opening is not None and last_opening >= latest_opening
        for lower, upper in sorted(inspected):
            if lower > inspected_until:
                break
            if upper >= inspected_until:
                inspected_until = upper
                tail_inspected |= inspected_until >= latest_opening
        if (
            timestamp_from <= latest_opening
            and not tail_inspected
            and (last_opening is None or next_opening != last_opening + interval)
            and (
                last_opening is None
                or last_opening < get_complete_interval_end(latest_opening, frequency)
                or latest_opening - last_opening >= interval / 2
                or (
                    last_opening < latest_opening
                    and last_opening
                    != get_complete_interval_end(last_opening, frequency)
                )
            )
        ):
            # The last stored interval can overlap a differently phased completed
            # candle. Its close is not proof that this last possible open was read.
            gaps.append((min(covered_until, latest_opening), timestamp_to))
        if (
            symbol.exchange == Exchange.HYPERLIQUID
            and timestamp_from > latest_opening
            and covered_until < timestamp_to
            and not tail_inspected
            and not any(
                lower <= timestamp_from and upper + interval >= timestamp_to
                for lower, upper in inspected
            )
        ):
            # Native T may complete a bar before its nominal interval ends.
            gaps.append((timestamp_from, timestamp_to))
        windows = []
        for ts_from, ts_to in sorted(gaps):
            ts_from = max(context_from, ts_from - interval)
            ts_from = max(
                context_from, min(ts_from, native_openings.get(ts_from, ts_from))
            )
            ts_to = min(timestamp_to, ts_to + interval)
            if windows and ts_from <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], ts_to))
            else:
                windows.append((ts_from, ts_to))
        windows.reverse()

    for ts_from, ts_to in windows:
        data_frame = exchange_candles_api(
            symbol,
            ts_from,
            ts_to,
            resolution=resolution,
        )
        data_frame.attrs["fetched_from"] = ts_from
        data_frame.attrs["fetched_until"] = min(
            ts_to, parse_datetime(data_frame.attrs.get("coverage_end", ts_to))
        )
        ExchangeCandleData.write(
            symbol,
            frequency,
            ts_from,
            ts_to,
            data_frame,
            replace_window=retry,
            offset_minutes=(
                0
                if symbol.exchange == Exchange.BITFINEX
                and frequency not in BITFINEX_TIME_FRAMES_BY_MINUTES
                else None
            ),
            assert_lease_owned=assert_lease_owned,
        )
