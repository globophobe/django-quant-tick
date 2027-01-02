"""Capture market units and margin rules without fetching trader portfolios.

Discover the configuration account by discriminator, then read it and its asset
map together at a finalized slot. Retain only the settings needed by historical
equity/position stress. Block time and retrieval availability are separate;
current rules do not establish what the rules were before the first capture.
"""

from datetime import UTC, datetime, timedelta
from itertools import pairwise

from quant_tick.lib import get_current_time

from ..quicknode.solana import rpc
from .accounts import TAGS, account_bytes, unpack
from .events import PROGRAM, decode58, encode58
from .markets import matches_market


def configuration(row):
    data = account_bytes(row["account"])
    if (
        TAGS.get(data[:8]) != "global_configuration"
        or len(data) < 1120
        or data[8:40] != decode58(row["pubkey"])
        or data[505] > 18
    ):
        raise ValueError("Invalid Phoenix risk configuration")
    return data


def decode_parameters(result, target):
    slot = result["context"]["slot"]
    if type(slot) is not int or slot <= 0 or len(result["value"]) != 2:
        raise ValueError("Invalid Phoenix risk parameter snapshot")
    config, asset_map = result["value"]
    data = configuration(config)
    if data[360:392] != decode58(asset_map["pubkey"]):
        raise ValueError("Phoenix risk asset map identity mismatch")
    quote_decimals = data[505]
    data = account_bytes(asset_map["account"])
    used, tombstones, capacity = unpack("IIQ", data, 32)
    if (
        TAGS.get(data[:8]) != "perp_asset_map"
        or not 0 <= tombstones <= used <= capacity == 1024
        or len(data) != 1622064
    ):
        raise ValueError("Invalid Phoenix risk asset map")
    markets, assets = {}, set()
    for index in range(used):
        start = 48 + index * 1584
        meta = data[start + 16 : start + 1584]
        if meta[1450] or meta[-1] != 0:
            continue
        symbol = data[start : start + 16].rstrip(b"\0").decode("ascii")
        tick_size, lower, decimals, _, upper = unpack("QHbBH", meta, 936)
        asset = lower | upper << 16
        tiers = [unpack("QQQ", meta, 1016 + i * 24) for i in range(4)]
        upnl = unpack("Q", meta, 1112)[0]
        maintenance = unpack("H", meta, 1192)[0]
        if (
            not symbol
            or symbol in markets
            or asset in assets
            or not tick_size
            or not -18 <= decimals <= 18
            or not 0 <= upnl <= 10000
            or not 0 < maintenance <= 10000
            or any(
                bound <= 0 or leverage <= 0 or risk > 10000
                for bound, leverage, risk in tiers
            )
            or any(
                a[0] >= b[0] or a[1] < b[1] or a[2] > b[2] for a, b in pairwise(tiers)
            )
        ):
            raise ValueError("Invalid Phoenix margin parameters")
        assets.add(asset)
        markets[symbol] = {
            "asset_id": asset,
            "tick_size": tick_size,
            "decimals": decimals,
            "tiers": tiers,
            "upnl_factor": upnl,
            "maintenance_factor": maintenance,
        }
    matches = [name for name in markets if matches_market(target, name)]
    if not matches:
        raise ValueError(f"Phoenix risk parameters omit {target}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous Phoenix risk market {target}")
    return {"slot": slot, "markets": markets, "quote_decimals": quote_decimals}


def fetch_parameters(target):
    tag = next(tag for tag, kind in TAGS.items() if kind == "global_configuration")
    options = {"encoding": "base64+zstd", "commitment": "finalized"}
    found = rpc(
        "getProgramAccounts",
        [
            PROGRAM,
            {
                **options,
                "withContext": True,
                "filters": [{"memcmp": {"offset": 0, "bytes": encode58(tag)}}],
            },
        ],
    )
    if len(found["value"]) != 1:
        raise ValueError("Phoenix must have exactly one risk configuration")
    first_slot = found["context"]["slot"]
    if type(first_slot) is not int or first_slot <= 0:
        raise ValueError("Invalid Phoenix configuration slot")
    config = found["value"][0]
    data = configuration(config)
    keys = [config["pubkey"], encode58(data[360:392])]
    result = rpc(
        "getMultipleAccounts", [keys, {**options, "minContextSlot": first_slot}]
    )
    slot = result["context"]["slot"]
    if type(slot) is not int or slot < first_slot or len(result["value"]) != 2:
        raise ValueError("Invalid Phoenix risk account response")
    if any(row is None for row in result["value"]):
        raise ValueError("Phoenix risk account is missing")
    state = decode_parameters(
        {
            "context": result["context"],
            "value": [
                {"pubkey": key, "account": row}
                for key, row in zip(keys, result["value"], strict=True)
            ],
        },
        target,
    )
    timestamp = rpc("getBlockTime", [slot])
    if type(timestamp) is not int:
        raise ValueError("Invalid Phoenix risk block time")
    observed = datetime.fromtimestamp(timestamp, UTC)
    received = get_current_time()
    if not timedelta(0) <= received - observed <= timedelta(minutes=5):
        raise ValueError("Phoenix risk parameters are stale or in the future")
    return {**state, "timestamp": observed, "available_at": received}
