"""Recoverable BTC stress using portfolio equity and all-market positions.

Both current collection and historical retries use the native hour-end state,
matched to the position checkpoint at that boundary. Mid-hour live portfolios
remain separate reference evidence. Only BTC moves; positive unrealized profit
discounts and size-dependent margin apply across the portfolio. Resting-order
reserves and spot collateral cannot be reconstructed here. This is an estimate,
not a protocol liquidation price.

Historical cohorts come from validated position replay, never today's holders.
Prefer risk parameters observed before the hour; otherwise use the earliest
recorded rules as an explicit assumption. Retain their actual observation date;
this does not establish historical parameter correctness. Native history has no
indexing timestamp, so record retrieval availability rather than invent it.
"""

import logging
import struct
from decimal import Decimal
from functools import lru_cache

import pandas as pd

from quant_tick.lib import get_current_time

from ..liquidation_exposure import BANDS, VERSION, summarize
from ..quicknode.api import number
from .api import get_phoenix_response, to_millis
from .events import encode58
from .liquidation import ceil_div, margin

logger = logging.getLogger(__name__)
METHOD = "equity_position_estimate"


def observe(account, markets, quote_decimals):
    """Calculate from equity including full PnL/funding, without order reserves."""
    try:
        btc = account["positions"]["BTC"]
        market = markets["BTC"]
        size = Decimal(btc["size"]) * Decimal(10) ** -market["decimals"]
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
        raw, params, adjusted, required = parts["BTC"]
        sign = 1 if size > 0 else -1
        buffers = []
        for band in (0, *BANDS):
            ticks = btc["ticks"] * (100 - sign * band)
            ticks = ticks // 100 if sign == 1 else ceil_div(ticks, 100)
            pnl, maintenance = margin(raw, params, ticks)
            buffers.append((equity + pnl - adjusted + required - maintenance) * scale)
        price = (
            btc["ticks"]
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
    sizes = {key: number(value) for key, value in state["sizes"].items()}
    observations = {
        key: {
            "size": sizes[key],
            **observe(account, state["markets"], state["quote_decimals"]),
        }
        if "unknown" not in account
        else {"size": sizes[key], "unknown": account["unknown"]}
        for key, account in state["accounts"].items()
    }
    state["summary"] = {
        **summarize(sizes, observations),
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
        "collateral_composition_verified": False,
        "input_source": state["input_source"],
        "retryable": any(
            row.get("unknown")
            and row["unknown"]
            not in {"unsupported_spot_collateral", "changed_market_units"}
            for row in observations.values()
        ),
    }
    state["observations"] = observations
    return state


def history_reader():
    """Share daily pages within one collection run; subsequent runs read fresh."""
    return lru_cache(maxsize=2048)(account_history)


def account_history(user, day, end):
    params = {
        "resolution": "1h",
        "startTime": to_millis(day),
        "endTime": to_millis(end) - 1,
        "limit": 25,
    }
    equity = get_phoenix_response(f"/v1/traders/{user}/portfolio-values", params)
    positions = get_phoenix_response(f"/v1/traders/{user}/pnl/markets", params)
    if (
        not isinstance(equity, list)
        or not isinstance(positions, list)
        or len(equity) > 25
    ):
        raise ValueError("Invalid Phoenix portfolio history response")
    return equity, positions, get_current_time()


def boundary(rows, hour):
    found = [
        row
        for row in rows
        if pd.Timestamp(row["timestamp"], unit="s", tz="UTC") == hour
    ]
    if len(found) != 1:
        raise ValueError("missing_or_duplicate_boundary")
    row = found[0]
    if pd.Timestamp(row["startTime"], unit="s", tz="UTC") != hour - pd.Timedelta(
        hours=1
    ) or pd.Timestamp(row["endTime"], unit="s", tz="UTC") != hour - pd.Timedelta(
        seconds=1
    ):
        raise ValueError("incomplete_hour")
    return row


def historical_account(equity, series, hour, size, markets):
    """Match the native terminal BTC quantity to the independently replayed cohort."""
    try:
        point = boundary(equity, hour)
        if point.get("spotCollaterals"):
            return {"unknown": "unsupported_spot_collateral"}
        positions = {}
        for item in series:
            row = boundary(item["points"], hour)
            symbol = item["symbol"]
            if symbol in positions:
                raise ValueError("duplicate_market")
            if not row["baseLots"] and not row["virtualQuoteLots"]:
                continue
            market = markets[symbol]
            if (
                item["tickSize"] != market["tick_size"]
                or item["baseDecimals"] != market["decimals"]
            ):
                raise ValueError("changed_market_units")
            values = row["baseLots"], row["virtualQuoteLots"], row["markPrice"]
            if any(type(value) is not int for value in values):
                raise ValueError("invalid_position_units")
            positions[symbol] = dict(
                zip(("size", "quote", "ticks"), values, strict=True)
            )
        actual = (
            Decimal(positions["BTC"]["size"])
            * Decimal(10) ** -markets["BTC"]["decimals"]
        )
        if actual != size:
            raise ValueError("position_history_disagrees")
        return {"equity": number(point["value"]), "positions": positions}
    except (KeyError, TypeError):
        return {"unknown": "incomplete_portfolio_history"}
    except ValueError as exc:
        return {"unknown": str(exc)}


def fetch_snapshot(
    hour, replay, reference, *, read_history=None, assert_lease_owned=None
):
    read_history = read_history or account_history
    parameters_time = pd.Timestamp(reference["summary"]["reference_timestamp"])
    markets = {row["symbol"]: row for row in reference["markets"].values()}
    scale = Decimal(10) ** -replay["base_lot_decimals"]
    sizes = {key: Decimal(value) * scale for key, value in replay["positions"].items()}
    day = (hour - pd.Timedelta(seconds=1)).floor("D")
    end = min(day + pd.Timedelta(days=1), pd.Timestamp(get_current_time()).floor("h"))
    accounts, raw, available = {}, {}, []
    for index, (user, size) in enumerate(sizes.items()):
        if assert_lease_owned:
            assert_lease_owned()
        if index % 50 == 0:
            logger.info(
                "Phoenix BTC: liquidation history %s, accounts %s/%s",
                hour,
                index,
                len(sizes),
            )
        equity, series, received = read_history(encode58(bytes.fromhex(user)), day, end)
        accounts[user] = historical_account(equity, series, hour, size, markets)
        # Retain the actual evidence, including missing/unsupported observations.
        raw[user] = {
            "equity": [
                r for r in equity if r.get("timestamp") == int(hour.timestamp())
            ],
            "positions": [
                {
                    **s,
                    "points": [
                        r
                        for r in s["points"]
                        if r.get("timestamp") == int(hour.timestamp())
                    ],
                }
                for s in series
            ],
        }
        available.append(received)
    return summarize_state(
        {
            "version": VERSION,
            "timestamp": hour,
            "reference_timestamp": hour,
            "available_at": max(available, default=get_current_time()),
            "parameters_timestamp": parameters_time,
            "markets": markets,
            "quote_decimals": reference["quote_decimals"],
            "sizes": sizes,
            "accounts": accounts,
            "native_history": raw,
            "input_source": "native_history",
        }
    )
