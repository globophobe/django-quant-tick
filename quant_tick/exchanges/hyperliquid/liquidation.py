"""Maintenance tiers and indexed-cohort coverage for archived perpetual stress."""

from decimal import Decimal

from ..quicknode.api import number


def maintenance(size, price, tiers):
    notional = abs(size) * price
    value = Decimal(0)
    previous = None
    for index, tier in enumerate(tiers):
        lower, leverage = (
            number(tier["lowerBound"]),
            number(tier["maxLeverage"], positive=True),
        )
        if (index == 0 and lower != 0) or (previous is not None and lower <= previous):
            raise ValueError("Invalid Hyperliquid maintenance tiers")
        upper = (
            number(tiers[index + 1]["lowerBound"])
            if index + 1 < len(tiers)
            else notional
        )
        value += max(Decimal(0), min(notional, upper) - lower) / (2 * leverage)
        previous = lower
    if not tiers:
        raise ValueError("Missing Hyperliquid maintenance tiers")
    return value


def selection_coverage(census, totals, observations):
    """All quantities here belong to the dated selection index, not live OI."""
    result = {}
    for side, sign in (("long", 1), ("short", -1)):
        positions = {key: abs(size) for key, size in census.items() if size * sign > 0}
        sampled = sum(positions.values(), Decimal(0))
        total, accounts = totals[side + "_size"], totals[side + "_accounts"]
        if sampled > total or len(positions) > accounts:
            raise ValueError("Portfolio sample exceeds its reference census")
        unknown = {}
        missing = 0
        for key, size in positions.items():
            row = observations.get(key, {})
            if row.get("size") is not None:
                continue
            reason = row.get("unknown", "missing_portfolio")
            unknown[reason] = unknown.get(reason, Decimal(0)) + size
            missing += 1
        result[side] = {
            "size": total,
            "accounts": accounts,
            "sampled_size": sampled,
            "sampled_accounts": len(positions),
            "sampled_share": sampled / total if total else None,
            "unobserved_size": sum(unknown.values(), Decimal(0)),
            "unobserved_accounts": missing,
            "unobserved_by_reason": unknown,
        }
    return result
