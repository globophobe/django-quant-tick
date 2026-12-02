"""Reverse cash and all-market positions using Phoenix's accounting events.

Trade fees, realized PnL, funding, transfers and paid withdrawals change cash.
Queued/replaced/dropped withdrawals do not reserve or debit principal. Funding
and transfer summary events must not duplicate their constituent PnL changes.
Spot balances are replayed to identify unsupported collateral, not valued as zero.
An unobserved funding basis stays unknown until an earlier event establishes it.
"""

VERSION = 2
LOCKED_DEPOSIT = 0xFFFF0001
SPOT_START = 0xFF000000


def compact(account):
    return {
        "collateral": account["collateral"],
        "positions": {
            str(asset): list(value) if asset < SPOT_START else [value[0], 0, 0]
            for asset, value in account["positions"].items()
            if asset != LOCKED_DEPOSIT
            and (value[0] or (asset < SPOT_START and value[1]))
        },
    }


class PortfolioReplay:
    def __init__(self, accounts, assets):
        self.accounts = {
            bytes.fromhex(key): {
                "collateral": row["collateral"],
                "positions": {
                    int(asset): list(value) for asset, value in row["positions"].items()
                },
            }
            for key, row in accounts.items()
        }
        self.assets = {int(key): dict(value) for key, value in assets.items()}
        for key, row in self.accounts.items():
            if (
                len(key) != 32
                or type(row["collateral"]) is not int
                or any(
                    len(pos) != 3
                    or any(type(value) is not int for value in pos[:2])
                    or (pos[2] is not None and type(pos[2]) is not int)
                    for pos in row["positions"].values()
                )
            ):
                raise ValueError("Invalid Phoenix portfolio checkpoint")

    def account(self, key):
        return self.accounts.setdefault(key, {"collateral": 0, "positions": {}})

    def dump(self):
        rows = {key.hex(): compact(row) for key, row in self.accounts.items()}
        return {
            key: row
            for key, row in rows.items()
            if row["collateral"] or row["positions"]
        }

    @classmethod
    def reconcile(cls, stored, incoming):
        """Check economic state and retain an established funding basis over unknown."""
        cls.check(stored.keys(), incoming.keys())
        for key, row in incoming.items():
            previous = stored[key]
            cls.check(previous["collateral"], row["collateral"])
            cls.check(previous["positions"].keys(), row["positions"].keys())
            for asset, position in row["positions"].items():
                old = previous["positions"][asset]
                cls.check(old[:2], position[:2])
                if position[2] is None:
                    position[2] = old[2]
                elif old[2] is not None:
                    cls.check(old[2], position[2])

    @staticmethod
    def check(actual, expected):
        if actual != expected:
            raise ValueError("Phoenix portfolio accounting continuity failed")

    def undo(self, groups):
        for group in reversed(groups):
            header, rates, steps = None, {}, []
            for event in group:
                kind = event["kind"]
                if kind == "Header":
                    header = event
                    self.assets[event["asset_id"]] = {
                        "symbol": event["symbol"],
                        "tick_size": event["tick_size"],
                        "decimals": event["base_lot_decimals"],
                    }
                elif kind in ("TradeSummary", "OrderFilled", "SplineFilled"):
                    if header is None:
                        raise ValueError("Phoenix execution lacks market units")
                    rates[header["asset_id"]] = event[
                        ("" if kind == "TradeSummary" else "maker_")
                        + "cumulative_funding_snapshot"
                    ]
                elif kind == "TraderFundingSettled":
                    rates[event["asset_id"]] = event["funding"]
                steps.append((header, event))
            for header, event in reversed(steps):
                kind = event["kind"]
                user = event.get("trader", event.get("maker"))
                if user is not None:
                    account = self.account(user)
                if kind == "PnL":
                    asset = event["asset_id"]
                    pos = account["positions"].setdefault(asset, [0, 0, None])
                    self.check(
                        pos[:2],
                        [event["base_lots_after"], event["virtual_quote_lots_after"]],
                    )
                    account["collateral"] -= (
                        event["realized_pnl"] + event["funding_payment"]
                    )
                    if not pos[0]:
                        pos[2] = rates.get(asset)
                    before = event["base_lots_before"]
                    if before:
                        self.check(event["funding_payment"] % abs(before), 0)
                        if pos[2] is not None:
                            pos[2] += event["funding_payment"] // before
                    else:
                        pos[2] = None
                    pos[:2] = [before, event["virtual_quote_lots_before"]]
                elif kind in ("TradeSummary", "OrderFilled", "SplineFilled"):
                    prefix = "" if kind == "TradeSummary" else "maker_"
                    self.check(
                        account["collateral"], event[prefix + "quote_lot_collateral"]
                    )
                    fee = (
                        event["fee_in_quote_lots"]
                        if not prefix
                        else -(
                            -event["quote_lots_filled"]
                            * event["maker_fee_rate"]
                            // 1_000_000
                        )
                    )
                    account["collateral"] += fee
                    pos = account["positions"].setdefault(
                        header["asset_id"], [0, 0, None]
                    )
                    self.check(
                        pos[:2],
                        [
                            event[prefix + "base_lot_position"],
                            event[prefix + "virtual_quote_lot_position"],
                        ],
                    )
                    if pos[0] and pos[2] is not None:
                        self.check(
                            pos[2], event[prefix + "cumulative_funding_snapshot"]
                        )
                    pos[2] = event[prefix + "cumulative_funding_snapshot"]
                elif kind == "TraderFundingSettled":
                    self.check(
                        account["collateral"] + event["funding_payment"],
                        event["balance"],
                    )
                elif kind == "TraderFundsDeposited":
                    self.check(account["collateral"], event["balance"])
                    account["collateral"] -= event["amount"]
                elif kind == "TraderCollateralTransferred":
                    for prefix, sign in (("src", 1), ("dst", -1)):
                        row = self.account(event[prefix + "_trader"])
                        self.check(row["collateral"], event[prefix + "_balance"])
                        row["collateral"] += sign * event["amount"]
                elif kind == "TraderFundsWithdrawn":
                    account["collateral"] += event["amount"]
                elif kind == "TraderFundsWithdrawnFeePayment":
                    account["collateral"] += event["fee"]
                elif kind == "LiquidationWithFee":
                    self.account(event["liquidated_trader"])["collateral"] += event[
                        "fee_charged"
                    ]
                    if event["liquidator_trader"]:
                        self.account(event["liquidator_trader"])["collateral"] -= event[
                            "fee_charged_liquidator_portion"
                        ]
                elif kind == "LiquidationTransferSummary":
                    self.account(event["liquidatee"])["collateral"] += event["haircut"]
                    self.account(event["liquidator"])["collateral"] -= event["haircut"]
                elif kind in ("SpotCollateralDeposited", "SpotCollateralWithdrawn"):
                    pos = account["positions"].setdefault(event["asset_id"], [0, 0, 0])
                    self.check(pos[0], event["balance"])
                    pos[0] += event["amount"] * (
                        -1 if kind == "SpotCollateralDeposited" else 1
                    )
