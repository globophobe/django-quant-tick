"""Phoenix margin arithmetic in integer quote lots (rise-public f67e8b4)."""

from .accounts import unpack


def tier_value(tiers, size, column):
    for index, tier in enumerate(tiers):
        if size <= tier[0]:
            if not index:
                return tier[column]
            before = tiers[index - 1]
            return (
                before[column] * (tier[0] - size) + tier[column] * (size - before[0])
            ) // (tier[0] - before[0])
    return 1 if column == 1 else 10000


def ceil_div(value, divisor):
    return -(-value // divisor)


def margin(position, market, ticks):
    """Return effective PnL plus funding and maintenance, both in quote lots."""
    size, quote, funding = unpack("qqq", position, 0)
    ask, _, bid, _, ask_size, ask_reduce, bid_size, bid_reduce = unpack(
        "8I", position, 32
    )
    ask_total = ask_size + min(ask_reduce, max(size, 0))
    bid_total = bid_size + min(bid_reduce, max(-size, 0))
    price = ticks * market["tick_size"]
    tiers = market["tiers"]
    initial = ceil_div(abs(size) * price, tier_value(tiers, abs(size), 1))
    additions = []
    for delta in (bid_size, -ask_size):
        exposure = abs(size + delta)
        extra = max(
            0, ceil_div(exposure * price, tier_value(tiers, exposure, 1)) - initial
        )
        additions.append(ceil_div(extra * tier_value(tiers, exposure, 2), 10000))
    initial += max(additions)
    initial += bid_total * max(0, bid * market["tick_size"] - price)
    initial += ask_total * max(0, price - ask * market["tick_size"]) if ask else 0
    pnl = size * price + quote
    if pnl > 0:
        pnl = ceil_div(pnl * market["upnl_factor"], 10000)
    pnl -= (market["funding"] - funding) * size
    return pnl, initial * market["maintenance_factor"] // 10000
