"""Read the latest finalized mark and funding strictly before an hourly boundary.

Verify indexing against the saved native ledger head before reading older prices.
Use slots to bound requests, then Phoenix execution clocks for the cutoff: RPC
blockTime can differ by seconds. Missing or stale marks/funding remain unknown.
"""

from ..quicknode.solana import address_transactions
from .history import decode_transaction


def market_prices(hour, replay, assets, *, assert_lease_owned=None):
    if not assets:
        return {}
    address = replay["price_history_address"]
    head = replay["price_history_head"]
    indexed = iter(address_transactions(address, replay["snapshot_slot"], limit=1))
    first = next(indexed, None)
    if (
        first is None
        or first["slot"] != head["slot"]
        or first["transaction"]["signatures"][0] != head["signature"]
    ):
        raise ValueError(
            "Phoenix price history has not reached the snapshot ledger boundary"
        )
    result = {}
    boundary, previous = int(hour.timestamp()), None
    for tx in address_transactions(address, replay["slot"]):
        if assert_lease_owned:
            assert_lease_owned()
        groups, clock = decode_transaction(tx, address)
        if clock is None:
            continue
        if previous is not None and clock > previous:
            raise ValueError("Phoenix price history clock is not newest first")
        previous = clock
        if clock >= boundary:
            continue
        if clock < boundary - 300:
            break
        for group in reversed(groups):
            for event in reversed(group):
                asset = event.get("asset_id")
                if event["kind"] != "PricesUpdated" or asset not in assets:
                    continue
                if event["mark"] <= 0:
                    raise ValueError("Invalid Phoenix historical mark price")
                row = result.setdefault(
                    asset,
                    {"ticks": event["mark"], "timestamp": clock, "slot": tx["slot"]},
                )
                if event["funding"] is not None:
                    row.setdefault("funding", event["funding"])
                    row.setdefault("funding_timestamp", clock)
        if assets <= result.keys() and all(
            "funding" in result[asset] for asset in assets
        ):
            break
    return result
