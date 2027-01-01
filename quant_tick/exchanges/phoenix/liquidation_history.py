"""Recoverable perpetual stress using portfolio equity and all-market positions.

Both current collection and historical retries use the same finalized boundary
portfolio, reconstructed from public Solana accounting events. Only the target
mark moves. Profit discounts and size-dependent margin apply to all positions.
Resting-order reserves and spot collateral cannot be reconstructed here. This is
an estimate, not a protocol liquidation price.

Historical cohorts come from validated position replay, never today's holders.
Prefer risk parameters observed before the hour; otherwise use the earliest
recorded rules as an explicit assumption. Retain their actual observation date;
this does not establish historical parameter correctness. Record retrieval time
separately from the boundary being reconstructed.
"""

import struct
from decimal import Decimal

import pandas as pd

from quant_tick.lib import get_current_time

from ..liquidation_exposure import BANDS, VERSION, summarize
from ..quicknode.api import number
from .liquidation import ceil_div, margin
from .portfolio_prices import market_prices
from .portfolios import SPOT_START
from .portfolios import VERSION as REPLAY_VERSION

METHOD = "equity_position_estimate"


def observe(account, markets, quote_decimals, *, target):
    """Calculate from equity including full PnL/funding, without order reserves."""
    try:
        stressed = account["positions"][target]
        market = markets[target]
        size = Decimal(stressed["size"]) * Decimal(10) ** -market["decimals"]
        scale = Decimal(10) ** -quote_decimals
        equity = number(account["equity"]) / scale
        parts = {}
        for symbol, position in account["positions"].items():
            params = {**markets[symbol], "funding": 0}
            raw = struct.pack("<qqq", position["size"], position["quote"], 0) + bytes(
                40
            )
            ticks = position["ticks"]
            if type(ticks) is not int or ticks <= 0:
                raise ValueError("invalid_mark_price")
            pnl = position["size"] * ticks * params["tick_size"] + position["quote"]
            adjusted, required = margin(raw, params, ticks)
            equity += adjusted - pnl - required
            parts[symbol] = raw, params, adjusted, required
        raw, params, adjusted, required = parts[target]
        sign = 1 if size > 0 else -1
        buffers = []
        for band in (0, *BANDS):
            ticks = stressed["ticks"] * (100 - sign * band)
            ticks = ticks // 100 if sign == 1 else ceil_div(ticks, 100)
            pnl, maintenance = margin(raw, params, ticks)
            buffers.append((equity + pnl - adjusted + required - maintenance) * scale)
        price = (
            stressed["ticks"]
            * market["tick_size"]
            * Decimal(10) ** (market["decimals"] - quote_decimals)
        )
        return {"size": size, "price": price, "buffers": buffers}
    except (KeyError, TypeError, struct.error):
        return {"unknown": "incomplete_portfolio"}
    except ValueError as exc:
        return {"unknown": str(exc)}


def summarize_state(state):
    """Retry missing inputs; unsupported collateral/units stay explicitly unknown."""
    # Existing version 4 checkpoints predate explicit target selection.
    target = state.get("target_symbol", "BTC")
    sizes = {key: number(value) for key, value in state["sizes"].items()}
    observations = {
        key: {
            "size": sizes[key],
            **observe(
                account, state["markets"], state["quote_decimals"], target=target
            ),
        }
        if "unknown" not in account
        else {"size": sizes[key], "unknown": account["unknown"]}
        for key, account in state["accounts"].items()
    }
    state["summary"] = {
        **summarize(sizes, observations),
        "target_symbol": target,
        "target_asset_id": state.get("target_asset_id"),
        "method": METHOD,
        "reference_timestamp": state["reference_timestamp"],
        "available_at": state["available_at"],
        "parameters_timestamp": state["parameters_timestamp"],
        "parameters_observed_before_hour": pd.Timestamp(state["parameters_timestamp"])
        <= pd.Timestamp(state["reference_timestamp"]),
        "sampling": "all_positions",
        "coverage_basis": "computable_observed_positions",
        "order_reserves_included": False,
        "historical_availability_verified": False,
        "collateral_composition_verified": True,
        "input_source": state["input_source"],
        "retryable": any(
            row.get("unknown")
            and row["unknown"]
            not in {
                "unsupported_spot_collateral",
                "changed_market_units",
                "changed_market_identity",
            }
            for row in observations.values()
        ),
    }
    state["observations"] = observations
    return state


def replayed_account(account, assets, prices, markets, quote_decimals):
    try:
        equity = account["collateral"]
        positions = {}
        for key, (size, quote, funding) in account["positions"].items():
            asset = int(key)
            if asset >= SPOT_START:
                if size:
                    return {"unknown": "unsupported_spot_collateral"}
                continue
            if not size and not quote:
                continue
            units = assets[str(asset)]
            symbol = units["symbol"]
            params = markets[symbol]
            # Earlier BTC parameter captures only identified markets by symbol.
            if params.get("asset_id", asset) != asset:
                return {"unknown": "changed_market_identity"}
            if (
                params["decimals"] != units["decimals"]
                or params["tick_size"] != units["tick_size"]
            ):
                return {"unknown": "changed_market_units"}
            point = prices[asset]
            if funding is None or "funding" not in point:
                return {"unknown": "missing_funding_basis"}
            if symbol in positions:
                raise ValueError("Duplicate Phoenix portfolio market")
            equity += size * point["ticks"] * units["tick_size"] + quote
            equity -= (point["funding"] - funding) * size
            positions[symbol] = {"size": size, "quote": quote, "ticks": point["ticks"]}
        return {
            "equity": Decimal(equity) * Decimal(10) ** -quote_decimals,
            "positions": positions,
        }
    except KeyError:
        return {"unknown": "incomplete_portfolio_inputs"}


def fetch_snapshot(hour, replay, parameters, *, target, assert_lease_owned=None):
    if replay.get("version") != REPLAY_VERSION:
        return None
    asset_id = replay["asset_id"]
    units = replay["assets"][str(asset_id)]
    if units["symbol"] != target or units["decimals"] != replay["base_lot_decimals"]:
        raise ValueError("Phoenix replay does not match the target market")
    if parameters["quote_decimals"] != replay["quote_decimals"]:
        raise ValueError("Phoenix historical quote units changed")
    scale = Decimal(10) ** -replay["base_lot_decimals"]
    sizes = {key: Decimal(value) * scale for key, value in replay["positions"].items()}
    portfolios = {key: replay["portfolios"][key] for key in sizes}
    assets = {
        int(asset)
        for row in portfolios.values()
        for asset, pos in row["positions"].items()
        if int(asset) < SPOT_START and (pos[0] or pos[1])
    }
    prices = market_prices(hour, replay, assets, assert_lease_owned=assert_lease_owned)
    accounts = {}
    for key, row in portfolios.items():
        if assert_lease_owned:
            assert_lease_owned()
        account = replayed_account(
            row,
            replay["assets"],
            prices,
            parameters["markets"],
            parameters["quote_decimals"],
        )
        if (
            "unknown" not in account
            and Decimal(account["positions"][target]["size"]) * scale != sizes[key]
        ):
            raise ValueError("Phoenix portfolio and target position disagree")
        accounts[key] = account
    return summarize_state(
        {
            "version": VERSION,
            "target_symbol": target,
            "target_asset_id": asset_id,
            "timestamp": hour,
            "reference_timestamp": hour,
            "available_at": get_current_time(),
            "parameters_timestamp": pd.Timestamp(parameters["timestamp"]),
            "markets": parameters["markets"],
            "quote_decimals": parameters["quote_decimals"],
            "sizes": sizes,
            "accounts": accounts,
            "portfolios": portfolios,
            "assets": replay["assets"],
            "prices": prices,
            "replay_slot": replay["slot"],
            "replay_before": replay.get("before"),
            "input_source": "solana_portfolio_replay",
        }
    )
