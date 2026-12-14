from collections.abc import Callable
from datetime import datetime, timedelta

from django.db import transaction
from pandas import DataFrame

from quant_tick.constants import Exchange, Frequency, SymbolType, TradeDataRetry
from quant_tick.controllers.s3 import ArchiveRetry, get_archive_followup_start
from quant_tick.lib import (
    get_complete_interval_end,
    get_current_time,
    iter_chunks,
    parse_datetime,
    parse_fixed_resolution_minutes,
)
from quant_tick.models import ExchangeCandleData, FundingData, Symbol, TradeData
from quant_tick.services.exchange_candles import ExchangeCandlePlanner
from quant_tick.services.trade_coverage import TradeWritePlan
from quant_tick.services.trade_retries import (
    DailyReplacement,
    report_empty_retries,
    retry_windows,
)

from .binance import binance_candles, binance_trades
from .binance.controllers import BinanceTradesREST, BinanceTradesS3
from .binance_futures import (
    binance_futures_candles,
    binance_futures_funding,
    binance_futures_trades,
)
from .binance_futures.controllers import (
    BinanceFuturesTradesREST,
    BinanceFuturesTradesS3,
)
from .binance_futures.funding import (
    BinanceFuturesFunding,
    get_binance_futures_funding_interval,
)
from .bitfinex import bitfinex_candles, bitfinex_funding, bitfinex_trades
from .bitfinex.candles import BITFINEX_TIME_FRAMES_BY_MINUTES
from .bitfinex.controllers import BitfinexTradeWindow
from .bitfinex.funding import BitfinexFunding
from .bybit import bybit_candles, bybit_funding, bybit_trades
from .bybit.candles import get_bybit_category
from .bybit.constants import CANDLE_RESOLUTIONS_BY_MINUTES as BYBIT_CANDLE_RESOLUTIONS
from .bybit.controllers import BybitSpotTradesS3, BybitTradesS3
from .bybit.funding import BybitFunding, get_bybit_funding_interval
from .coinbase import coinbase_candles, coinbase_trades
from .coinbase.candles import COINBASE_GRANULARITY_BY_MINUTES
from .coinbase.controllers import CoinbaseTrades
from .deribit import deribit_candles, deribit_funding, deribit_trades
from .deribit.constants import (
    CANDLE_RESOLUTIONS_BY_MINUTES as DERIBIT_CANDLE_RESOLUTIONS,
)
from .deribit.controllers import DeribitTrades
from .deribit.funding import DeribitFunding
from .funding import ExchangeFunding
from .hyperliquid import (
    hyperliquid_candles,
    hyperliquid_funding,
    hyperliquid_trades,
)
from .hyperliquid.controllers import HyperliquidTrades
from .hyperliquid.funding import HyperliquidFunding
from .phoenix import phoenix_candles, phoenix_funding, phoenix_trades
from .phoenix.constants import (
    CANDLE_RESOLUTIONS_BY_MINUTES as PHOENIX_CANDLE_RESOLUTIONS,
)
from .phoenix.controllers import PhoenixTrades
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

RETRY_ARCHIVES = {
    Exchange.BINANCE: BinanceTradesS3,
    Exchange.BINANCE_FUTURES: BinanceFuturesTradesS3,
    Exchange.BYBIT: BybitSpotTradesS3,
    Exchange.BYBIT_LINEAR: BybitTradesS3,
    Exchange.BYBIT_INVERSE: BybitTradesS3,
}
RETRY_READERS = {
    Exchange.BINANCE: BinanceTradesREST,
    Exchange.BINANCE_FUTURES: BinanceFuturesTradesREST,
    Exchange.COINBASE: CoinbaseTrades,
    Exchange.BITFINEX: BitfinexTradeWindow,
    Exchange.DERIBIT: DeribitTrades,
    Exchange.HYPERLIQUID: HyperliquidTrades,
    Exchange.PHOENIX: PhoenixTrades,
}
TRADE_SUPPORTED_EXCHANGES = frozenset(RETRY_ARCHIVES | RETRY_READERS)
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


def _retry_source(symbol, start, end):
    """Get the minute reference once and preserve the archive follow-up cutoff."""
    adapter = RETRY_READERS.get(symbol.exchange)
    if symbol.exchange in RETRY_ARCHIVES and start < get_archive_followup_start(start):
        adapter = None
    controller = adapter(symbol, start, end, None, retry=True) if adapter else None
    if symbol.exchange == Exchange.HYPERLIQUID:
        # The normal QuickNode OHLC fallback streams every fill. Use the
        # collector's independent minute totals for gaps in native coverage.
        native = controller.get_native_candles(start, end)
        candles = controller.get_validation_candles(start, end, native)
    else:
        candles = candles_api(symbol, start, end, resolution="1m")
    return candles, controller


def api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    retry: TradeDataRetry = False,
    verbose: bool = False,
    *,
    assert_lease_owned: Callable[[], None] | None = None,
    require_full_partitions: bool = False,
) -> None:
    """Fill requested gaps and selectively repair overlapping hours and days.

    The manual command requires explicit bounds covering each retry target.
    Rolling collection checks the complete stored partition on either edge.
    """
    writes = TradeWritePlan(symbol)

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
        report_only: bool = False,
    ) -> None:
        """Treat trades as raw only when the adapter supplies no named frames."""
        if report_only:
            empty_retries.update(
                row.timestamp
                for row in writes.originals(timestamp_from, timestamp_to)
                if row.frequency == Frequency.MINUTE and row.has_trades
            )
            return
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
            protect_empty=True,
            plan=writes,
            empty_retries=empty_retries if retry else None,
            stage=replacement.stage_for(timestamp_from, timestamp_to)
            if replacement
            else None,
            assert_lease_owned=assert_lease_owned,
        )

    with report_empty_retries(symbol) as empty_retries:
        windows = (
            retry_windows(
                writes,
                timestamp_from,
                timestamp_to,
                retry,
                get_source=_retry_source,
                archive=RETRY_ARCHIVES.get(symbol.exchange),
                assert_lease_owned=assert_lease_owned,
                empty_retries=empty_retries,
                require_full_partitions=require_full_partitions,
            )
            if retry
            else [(timestamp_from, timestamp_to, None, None)]
        )
        for start, end, replacement, repairs in windows:
            trades_api(
                symbol=symbol,
                timestamp_from=start,
                timestamp_to=end,
                on_data_frame=on_data_frame,
                retry=retry,
                verbose=verbose,
                staged=replacement,
                repairs=repairs,
            )
            if replacement is not None:
                replacement.commit(empty_retries)


def trades_api(
    symbol: Symbol,
    timestamp_from: datetime,
    timestamp_to: datetime,
    on_data_frame: Callable,
    retry: TradeDataRetry = False,
    verbose: bool = False,
    *,
    staged: DailyReplacement | None = None,
    repairs: ArchiveRetry | None = None,
) -> None:
    """Share uncommitted replacements between archive and follow-up passes."""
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
    if staged is not None and exchange in (
        Exchange.BINANCE,
        Exchange.BINANCE_FUTURES,
        *BYBIT_EXCHANGES,
    ):
        kwargs["staged"] = staged
    if repairs is not None:
        kwargs["repairs"] = repairs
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
    """Fetch and write missing candles, or replace completed coverage on a retry."""
    resolution = resolution or symbol.exchange_candle_resolution
    if not resolution:
        raise ValueError("Exchange candle resolution is required.")
    frequency = parse_fixed_resolution_minutes(resolution)
    windows = _exchange_candle_fetch_windows(
        symbol, timestamp_from, timestamp_to, frequency, retry=retry
    )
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


def _exchange_candle_fetch_windows(
    symbol, timestamp_from, timestamp_to, frequency, *, retry
):
    requested = symbol.clamp_timestamp_range(timestamp_from, timestamp_to)
    if requested is None:
        return []
    start, end = requested
    end = min(end, get_current_time())
    if retry:
        return [(start, end)] if start < end else []

    if frequency not in NATIVE_CANDLE_RESOLUTIONS.get(symbol.exchange, (frequency,)):
        interval = timedelta(minutes=frequency)
        bucket = get_complete_interval_end(start, frequency)
        start = bucket + interval if bucket < start else bucket
        end = get_complete_interval_end(end, frequency)
    if start >= end:
        return []
    return ExchangeCandlePlanner(symbol, frequency).missing_windows(start, end)
