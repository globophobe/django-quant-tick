from collections.abc import Callable
from datetime import datetime, timedelta

from django.db import transaction
from pandas import DataFrame, date_range

from quant_tick.constants import Exchange, SymbolType, TradeDataRetry
from quant_tick.lib import (
    get_complete_interval_end,
    iter_chunks,
    iter_missing,
    parse_fixed_resolution_minutes,
)
from quant_tick.models import ExchangeCandleData, FundingData, Symbol, TradeData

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
from .bitfinex.candles import BITFINEX_CANDLE_OFFSETS, BITFINEX_TIME_FRAMES_BY_MINUTES
from .bitfinex.funding import BitfinexFunding
from .bybit import bybit_candles, bybit_funding, bybit_trades
from .bybit.candles import get_bybit_category
from .bybit.funding import BybitFunding, get_bybit_funding_interval
from .coinbase import coinbase_candles, coinbase_trades
from .deribit import deribit_candles, deribit_funding, deribit_trades
from .deribit.funding import DeribitFunding
from .funding import ExchangeFunding
from .hyperliquid import (
    hyperliquid_candles,
    hyperliquid_funding,
    hyperliquid_trades,
)
from .hyperliquid.funding import HyperliquidFunding
from .phoenix import phoenix_candles, phoenix_funding, phoenix_trades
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
    """Dispatch candle fetching to the exchange-specific adapter."""
    exchange = symbol.exchange
    if exchange not in EXCHANGE_CANDLE_SUPPORTED_EXCHANGES:
        raise NotImplementedError(
            f"Exchange candle collection is not implemented for {exchange}."
        )
    api_symbol = symbol.api_symbol
    kwargs = {"timestamp_from": timestamp_from, "timestamp_to": timestamp_to}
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

    Gap planning uses the venue's normal candle anchor, with one interval of
    context on either side to include shifted native opens and their closes.
    Also inspect newly requested prefixes and complete intervals after each
    saved native close; interior gaps need not coincide with the normal grid.
    Gap reads only update returned observations. Explicit retries replace their
    covered window, respecting each native candle's own closing boundary.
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
    offset_minutes = 0
    if symbol.exchange == Exchange.BITFINEX:
        offset_minutes = BITFINEX_CANDLE_OFFSETS.get(frequency, 0)
    elif symbol.exchange == Exchange.DERIBIT and frequency == 1440:
        offset_minutes = 480
    elif frequency == 10080 and symbol.exchange in {
        Exchange.BINANCE,
        Exchange.BINANCE_FUTURES,
        *BYBIT_EXCHANGES,
        Exchange.HYPERLIQUID,
    }:
        offset_minutes = 4 * 1440  # Monday relative to the Unix epoch's Thursday.
    if timestamp_to <= timestamp_from:
        return
    windows = [(timestamp_from, timestamp_to)]
    if not retry:
        existing = list(
            ExchangeCandleData.objects.in_range(
                symbol,
                frequency,
                timestamp_from - interval,
                timestamp_to,
            ).values_list("timestamp", flat=True)
        )
        timestamps = date_range(
            get_complete_interval_end(
                timestamp_from, frequency, offset_minutes=offset_minutes
            ),
            get_complete_interval_end(
                timestamp_to, frequency, offset_minutes=offset_minutes
            ),
            freq=f"{frequency}min",
            inclusive="left",
        ).to_pydatetime()
        timestamps = [ts for ts in timestamps if ts >= timestamp_from]
        # A newly requested prefix can contain a completed shifted native open
        # even when every later grid timestamp is already stored.
        prefix_missing = not any(
            ts <= timestamp_from < ts + interval for ts in existing
        )
        if (
            prefix_missing
            and timestamp_from + interval <= timestamp_to
            and (not timestamps or timestamps[0] != timestamp_from)
        ):
            timestamps.insert(0, timestamp_from)
        planned = set(timestamps)
        covered_until = timestamp_from
        for timestamp in sorted(existing):
            if timestamp > covered_until and covered_until + interval <= timestamp_to:
                planned.add(covered_until)
            covered_until = max(covered_until, timestamp + interval)
        if covered_until + interval <= timestamp_to:
            planned.add(covered_until)
        timestamps = sorted(planned)
        windows = []
        for ts_from, ts_to in iter_missing(
            timestamp_from,
            timestamp_to,
            existing,
            value=f"{frequency}min",
            timestamps=timestamps,
        ):
            ts_from = max(timestamp_from, ts_from - interval)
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
