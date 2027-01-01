"""Phoenix accepts case-insensitive lookups but records symbols such as kBONK."""


def market_key(symbol: str) -> str:
    """Build a REST and lookup key. Keep venue spelling for events and state."""
    return symbol.strip().upper()


def matches_market(requested: str, native: str | None) -> bool:
    return isinstance(native, str) and native.upper() == market_key(requested)


def replay_symbol(replay, requested: str) -> str:
    """Resolve the configured market via the asset ID that owns the positions."""
    units = replay["assets"][str(replay["asset_id"])]
    if (
        not matches_market(requested, units["symbol"])
        or units["decimals"] != replay["base_lot_decimals"]
    ):
        raise ValueError("Phoenix replay does not match the target market")
    return units["symbol"]
