"""Recoverable hourly USDC perpetual stress estimates from one archived block.

Use the larger maintenance headroom under native and shared-USDC collateral
interpretations. Account abstraction modes are absent from SQL: this is an
estimate, not a venue liquidation price or validated portfolio-margin coverage.
It can understate exposure when collateral is not shared. Cash on unoccupied
DEXes is unavailable in older snapshots and is omitted consistently.

Only the target mark moves. Look up each position's archived margin-table ID
in the saved metadata. Table zero uses flat 20x.
Null margin mode denotes default cross only in decoded rows with global and
local asset indices. Older rows omit these fields and isolated collateral, so
their margin mode is unknown. Decoded inputs begin at block 1162110000 on
2026-09-26 19:05:55 UTC, so hourly estimates start at 20:00 UTC. Missing prices,
tables or portfolio inputs within supported history remain unknown. Save
metadata with the raw inputs.

Both live collection and backfill select state observed at or before the hour.
Later indexing does not change when that state existed. Preserve the latest
input indexing time as available_at; it is not proof of historical availability
of the complete estimate, which also uses the saved metadata catalog.
"""

import logging
import re
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from itertools import pairwise

import pandas as pd

from quant_tick.lib import get_current_time

from ..hyperliquid.api import post_hyperliquid_info
from ..hyperliquid.liquidation import maintenance, selection_coverage
from ..liquidation_exposure import BANDS, VERSION, summarize
from .api import coin_literal, number, query, time_literal, timestamp

METHOD = "balance_aware_archive"
TABLES = (
    "hyperliquid_clearinghouse_states",
    "hyperliquid_spot_clearinghouse_states",
    "hyperliquid_oracle_prices",
)
ACCOUNT_LIMIT = 1000
HISTORY_START = pd.Timestamp("2026-09-26T20:00:00Z")
MAX_AGE = pd.Timedelta(minutes=30)
POSITION_LIMIT = 20000
MARK_LIMIT = 2000
logger = logging.getLogger(__name__)


def margin_mode(row):
    mode = row["margin_mode"]
    if mode is None:
        if any(row.get(key) is None for key in ("global_asset_idx", "local_asset_idx")):
            raise ValueError("missing_margin_mode")
        mode = "cross"
    if mode not in ("cross", "isolated"):
        raise ValueError("unknown_margin_mode")
    return mode


@lru_cache(maxsize=1)
def risk_metadata(day):
    return {
        "metas": post_hyperliquid_info({"type": "allPerpMetas"}),
        "fetched_at": get_current_time(),
    }


class UnsupportedCollateral(ValueError):
    """Statistics are available but the USDC exposure calculation cannot apply."""


class Market:
    """Resolve a native or builder-deployed coin once for an archive window."""

    def __init__(self, coin):
        literal = coin_literal(coin)
        if coin.startswith("@"):
            raise ValueError("Liquidation exposure requires a perpetual market")
        self.metadata = risk_metadata(get_current_time().date())
        metas = self.metadata["metas"]
        matches = [
            dex
            for dex, meta in enumerate(metas)
            for asset in meta["universe"]
            if asset["name"] == coin
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one Hyperliquid perpetual market for {coin}")
        self.clearinghouse = matches[0]
        collateral = metas[self.clearinghouse]["collateralToken"]
        if type(collateral) is not int or collateral < 0:
            raise ValueError(f"Invalid Hyperliquid collateral token for {coin}")
        if collateral != 0:
            raise UnsupportedCollateral(
                f"Liquidation exposure requires USDC collateral for {coin}"
            )
        self.coin = coin
        self.predicate = f"clearinghouse={self.clearinghouse} AND coin={literal}"


def anchors(start, end, market: Market):
    """List fresh candidate states newest first for each observation boundary.

    Wait for every table to advance beyond each block before reading its rows.
    Check the complete portfolio and spot inputs when fetching each candidate;
    the collector tries older candidates when the newer state is unusable.
    """
    rows = query(
        "SELECT block_number,snapshot_time,indexed_at "
        f"FROM hyperliquid_oracle_prices FINAL WHERE {market.predicate} "
        f"AND snapshot_time >= {time_literal(start - MAX_AGE)} "
        f"AND snapshot_time < {time_literal(end)} ORDER BY block_number DESC LIMIT 1001"
    )
    if len(rows) >= 1001:
        raise ValueError("QuickNode liquidation snapshot limit reached")
    if not rows:
        return {}
    if any(int(a["block_number"]) <= int(b["block_number"]) for a, b in pairwise(rows)):
        raise ValueError("QuickNode liquidation anchors are unordered or duplicated")
    latest = [
        query(f"SELECT block_number FROM {table} ORDER BY block_number DESC LIMIT 1")
        for table in TABLES
    ]
    if any(not result for result in latest):
        return {}
    watermark = min(int(result[0]["block_number"]) for result in latest)
    result = {}
    for hour in pd.date_range(start, end, freq="h", inclusive="left"):
        for row in rows:
            moment = timestamp(row["snapshot_time"])
            if (
                int(row["block_number"]) < watermark
                and pd.Timedelta(0) <= hour - moment <= MAX_AGE
                and moment <= timestamp(row["indexed_at"])
            ):
                result.setdefault(hour, []).append(row)
    return result


class Portfolio:
    def __init__(self, state):
        self.assets = {
            (dex, asset["name"]): asset
            for dex, meta in enumerate(state["metas"])
            for asset in meta["universe"]
        }
        self.tables = {
            (dex, key): value["marginTiers"]
            for dex, meta in enumerate(state["metas"])
            for key, value in meta["marginTables"]
        }
        self.usdc_dexes = {
            dex
            for dex, meta in enumerate(state["metas"])
            if meta["collateralToken"] == 0
        }
        self.marks = {(r["clearinghouse"], r["coin"]): r for r in state["marks"]}
        self.spot = {r["user"]: number(r["total"]) / 10**8 for r in state["spot"]}
        self.positions = defaultdict(list)
        for row in state["positions"]:
            self.positions[row["user"]].append(row)

    def position(self, row):
        key = row["clearinghouse"], row["coin"]
        decimals = int(self.assets[key]["szDecimals"])
        if not 0 <= decimals <= 6:
            raise ValueError("invalid_position_precision")
        size = number(row["size"]) / 10**decimals
        price = number(self.marks[key]["mark_px"], positive=True) / 10 ** (6 - decimals)
        table = int(row["margin"]) or 20
        tiers = self.tables.get((row["clearinghouse"], table))
        if tiers is None and 0 < table < 50:
            tiers = [{"lowerBound": "0", "maxLeverage": table}]
        if tiers is None:
            raise ValueError("missing_margin_table")
        return size, price, tiers

    def buffers(self, target, shared):
        mode = margin_mode(target)
        size, price, tiers = self.position(target)
        target_margin = maintenance(size, price, tiers)
        if mode == "isolated":
            if target.get("isolated_margin_raw") is None:
                raise ValueError("missing_isolated_margin")
            equity = number(target["isolated_margin_raw"]) / 10**6 + size * price
            required = target_margin
        else:
            indices = self.usdc_dexes if shared else {target["clearinghouse"]}
            equity = self.spot.get(target["user"], Decimal(0)) if shared else Decimal(0)
            required, cash = Decimal(0), {}
            for row in self.positions[target["user"]]:
                dex = row["clearinghouse"]
                if dex not in indices:
                    # Metadata is required even to decide which collateral applies.
                    if (dex, row["coin"]) not in self.assets:
                        raise ValueError("missing_market_metadata")
                    continue
                balance = number(row["usdc_balance"])
                if dex in cash and cash[dex] != balance:
                    raise ValueError("inconsistent_cash_balance")
                cash[dex] = balance
                if not row["size"] or margin_mode(row) == "isolated":
                    continue
                qty, mark, table = self.position(row)
                equity += qty * mark
                required += maintenance(qty, mark, table)
            equity += sum(cash.values(), Decimal(0)) / 10**6
        direction = 1 if size > 0 else -1
        values = []
        for band in (0, *BANDS):
            stressed = price * (1 - Decimal(direction * band) / 100)
            values.append(
                equity
                + size * (stressed - price)
                - required
                + target_margin
                - maintenance(size, stressed, tiers)
            )
        return values

    def observe(self, target):
        try:
            size, price, _ = self.position(target)
            native, shared = self.buffers(target, False), self.buffers(target, True)
            return {
                "size": size,
                "price": price,
                "buffers": [max(a, b) for a, b in zip(native, shared, strict=True)],
            }
        except (KeyError, TypeError):
            return {"unknown": "incomplete_portfolio"}
        except ValueError as exc:
            return {"unknown": str(exc)}


def fetch_snapshot(hour, anchor, market: Market):
    """Match archived state by block, with each row fresh and observed by hour.

    QuickNode's snapshot_time can differ across dates within the same block.
    Read the complete block before checking freshness and indexing times.
    An empty or unbalanced census rejects this candidate, allowing collection
    to try another fresh block without publishing incomplete positions.
    """
    block = int(anchor["block_number"])
    moment = timestamp(anchor["snapshot_time"])
    totals = query(
        "SELECT sumIf(size,size>0) AS long_size,-sumIf(size,size<0) AS short_size,"
        "countIf(size>0) AS long_accounts,countIf(size<0) AS short_accounts "
        f"FROM {TABLES[0]} FINAL WHERE block_number={block} "
        f"AND {market.predicate} LIMIT 1"
    )
    if len(totals) != 1:
        raise ValueError("QuickNode omitted the liquidation position census")
    totals = totals[0]
    long_size, short_size = number(totals["long_size"]), number(totals["short_size"])
    if long_size <= 0 or long_size != short_size:
        logger.warning(
            "QuickNode rejected liquidation snapshot %s: "
            "empty or unbalanced positions (raw long=%s, short=%s)",
            block,
            long_size,
            short_size,
        )
        return None
    cohort = query(
        f"SELECT * FROM {TABLES[0]} FINAL WHERE block_number={block} "
        f"AND {market.predicate} AND size!=0 "
        f"ORDER BY abs(size) DESC,user LIMIT {ACCOUNT_LIMIT}"
    )
    users = {r["user"] for r in cohort}
    count = min(
        ACCOUNT_LIMIT, int(totals["long_accounts"]) + int(totals["short_accounts"])
    )
    if (
        len(cohort) != count
        or len(users) != count
        or any(
            r["clearinghouse"] != market.clearinghouse or r["coin"] != market.coin
            for r in cohort
        )
        or any(not re.fullmatch(r"0x[0-9a-f]{40}", user) for user in users)
    ):
        raise ValueError("QuickNode returned an incomplete liquidation cohort")
    user_sql = ",".join("'" + user + "'" for user in sorted(users))
    positions = query(
        f"SELECT * FROM {TABLES[0]} FINAL WHERE block_number={block} "
        f"AND user IN ({user_sql}) LIMIT {POSITION_LIMIT}"
    )
    # A genuinely empty selected USDC cohort differs from an absent spot snapshot.
    spot_index = query(
        f"SELECT count() AS rows,max(indexed_at) AS indexed_at FROM {TABLES[1]} FINAL "
        f"WHERE block_number={block} LIMIT 1"
    )
    if len(spot_index) != 1 or not int(spot_index[0]["rows"]):
        return None
    spot = query(
        f"SELECT * FROM {TABLES[1]} FINAL WHERE block_number={block} "
        f"AND token_idx=0 AND user IN ({user_sql}) LIMIT {ACCOUNT_LIMIT + 1}"
    )
    marks = query(
        f"SELECT * FROM {TABLES[2]} FINAL WHERE block_number={block} LIMIT {MARK_LIMIT}"
    )
    if (
        len(positions) >= POSITION_LIMIT
        or len(spot) > ACCOUNT_LIMIT
        or len(marks) >= MARK_LIMIT
    ):
        raise ValueError("QuickNode liquidation input limit reached")
    for rows, keys in (
        (positions, ("user", "clearinghouse", "asset_idx")),
        (spot, ("user",)),
        (marks, ("clearinghouse", "asset_idx")),
    ):
        if len({tuple(r[k] for k in keys) for r in rows}) != len(rows):
            raise ValueError("QuickNode returned duplicate liquidation inputs")
    inputs = [anchor, *cohort, *positions, *spot, *marks]
    for row in inputs:
        if (
            int(row["block_number"]) != block
            or timestamp(row["indexed_at"]) < timestamp(row["snapshot_time"])
            or ("user" in row and row["user"] not in users)
        ):
            raise ValueError("QuickNode mixed liquidation snapshot inputs")
    selected = {
        r["user"]: r
        for r in positions
        if r["clearinghouse"] == market.clearinghouse and r["coin"] == market.coin
    }
    if any(selected.get(r["user"]) != r for r in cohort):
        raise ValueError(
            f"QuickNode omitted selected {market.coin} portfolio positions"
        )
    available = max(timestamp(r["indexed_at"]) for r in [*inputs, *spot_index])
    if any(
        not pd.Timedelta(0) <= hour - timestamp(r["snapshot_time"]) <= MAX_AGE
        for r in inputs
    ):
        return None
    state = {
        "version": VERSION,
        "target_symbol": market.coin,
        "target_clearinghouse": market.clearinghouse,
        "timestamp": hour,
        "available_at": available,
        "collected_at": get_current_time(),
        "anchor": anchor,
        "totals": totals,
        "cohort": cohort,
        "positions": positions,
        "spot": spot,
        "marks": marks,
        "metas": market.metadata["metas"],
        "metadata_fetched_at": market.metadata["fetched_at"],
    }
    portfolio = Portfolio(state)
    asset = portfolio.assets[market.clearinghouse, market.coin]
    scale = Decimal(10) ** int(asset["szDecimals"])
    sizes = {r["user"]: number(r["size"]) / scale for r in cohort}
    observations = {
        r["user"]: {"size": sizes[r["user"]], **portfolio.observe(r)} for r in cohort
    }
    summary = summarize(sizes, observations)
    summary.update(
        target_symbol=market.coin,
        target_clearinghouse=market.clearinghouse,
        method=METHOD,
        reference_timestamp=moment,
        reference_block=block,
        available_at=available,
        collected_at=state["collected_at"],
        sampling="largest_positions",
        account_limit=ACCOUNT_LIMIT,
        coverage_basis="computable_sample_positions",
        account_modes_verified=False,
        selection={
            "timestamp": moment,
            "block": block,
            **selection_coverage(
                sizes,
                {
                    **totals,
                    "long_size": number(totals["long_size"]) / scale,
                    "short_size": number(totals["short_size"]) / scale,
                },
                observations,
            ),
        },
    )
    state.update(summary=summary, observations=observations)
    return state
