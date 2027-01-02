import gzip
import json
import os
import sqlite3
from contextlib import closing
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from django.core.files.storage import default_storage
from django.core.management import call_command
from django.db import transaction
from django.test import SimpleTestCase, TestCase, override_settings

from quant_tick.constants import CheckpointType, Exchange, SymbolType
from quant_tick.exchanges import liquidation_snapshots as snapshots
from quant_tick.exchanges.hyperliquid import liquidation as hyperliquid
from quant_tick.exchanges.liquidation_exposure import VERSION, summarize
from quant_tick.exchanges.perpetual_stats import perpetual_stats
from quant_tick.exchanges.phoenix import accounts
from quant_tick.exchanges.phoenix import liquidation_history as phoenix_archive
from quant_tick.exchanges.phoenix import risk_parameters as phoenix_parameters
from quant_tick.exchanges.phoenix.history import PhoenixPositionHistory
from quant_tick.exchanges.quicknode import liquidation as archive
from quant_tick.models import Checkpoint, PerpetualStatsData, Symbol

from .base import FileTransactionTestCase


def fixture(name):
    path = Path(__file__).parents[1] / "fixtures" / name
    return json.loads(gzip.decompress(path.read_bytes()))


def phoenix_risk_responses(raw, observed):
    return [
        {**raw, "value": raw["value"][:1]},
        {**raw, "value": [row["account"] for row in raw["value"]]},
        int(observed.timestamp()),
    ]


def phoenix_history_inputs(hour):
    user, counterparty = "01" * 32, "02" * 32
    market = {
        "tick_size": 1,
        "decimals": 0,
        "tiers": [(1000, 20, 0)] * 4,
        "upnl_factor": 10000,
        "maintenance_factor": 5000,
    }
    parameters = {
        "timestamp": hour + pd.Timedelta(minutes=20),
        "available_at": hour + pd.Timedelta(minutes=20),
        "markets": {"BTC": market},
        "quote_decimals": 0,
    }
    replay = {
        "version": 2,
        "slot": 100,
        "asset_id": 1,
        "history_address": "history",
        "history_head": {"slot": 100, "signature": "saved-signature"},
        "clock": None,
        "quote_decimals": 0,
        "positions": {user: 1, counterparty: -1},
        "base_lot_decimals": 0,
        "portfolios": {
            user: {"collateral": 60, "positions": {"1": [1, -1000, 2]}},
            counterparty: {"collateral": 60, "positions": {"1": [-1, 1000, 2]}},
        },
        "assets": {"1": {"symbol": "BTC", "tick_size": 1, "decimals": 0}},
    }
    prices = {1: {"ticks": 1000, "funding": 2}}
    return parameters, replay, prices


class LiquidationMathTest(SimpleTestCase):
    def test_cumulative_bands_keep_unknown_and_already_exposed_separate(self):
        for sign, side in ((1, "long"), (-1, "short")):
            census = {
                key: sign * Decimal(size) for key, size in enumerate((1, 2, 3, 4, 5))
            }
            rows = {
                key: {
                    "size": census[key],
                    "price": Decimal(100),
                    "buffers": list(map(Decimal, values)),
                }
                for key, values in enumerate(
                    (
                        (10, 1, 0, -1, -2, -3),
                        (10, -1, -2, -3, -4, -5),
                        (0, -1, -2, -3, -4, -5),
                    )
                )
            }
            rows[3] = {
                "size": census[3],
                "unknown": "unsupported_account_mode",
            }
            result = summarize(census, rows)[side]
            self.assertEqual(result["coverage"], Decimal(6) / 15)
            self.assertEqual(
                result["unknown_by_reason"],
                {
                    "unsupported_account_mode": Decimal(4),
                    "missing_portfolio": Decimal(5),
                },
            )
            self.assertEqual(
                [result[k]["size"] for k in ("already", "1", "3", "5")],
                list(map(Decimal, (3, 2, 3, 3))),
            )
            self.assertEqual(result["3"]["observed_share"], Decimal("0.2"))
            self.assertEqual(result["3"]["largest_account_share"], Decimal(2) / 3)
            result = summarize(census, {})[side]
            self.assertEqual(result["coverage"], 0)
            self.assertIsNone(result["5"]["size"])

            rows[3]["size"] *= 2
            with self.assertRaisesRegex(ValueError, "quantities disagree"):
                summarize(census, rows)

    def test_selection_coverage_does_not_claim_current_quantities(self):
        totals = {
            "long_size": Decimal(10),
            "short_size": Decimal(10),
            "long_accounts": 8,
            "short_accounts": 8,
        }
        result = hyperliquid.selection_coverage({"one": Decimal(2)}, totals, {})
        self.assertEqual(
            result["long"]["unobserved_by_reason"],
            {"missing_portfolio": Decimal(2)},
        )
        self.assertEqual(result["long"]["sampled_share"], Decimal("0.2"))
        self.assertEqual(result["short"]["sampled_share"], 0)
        self.assertEqual(result["short"]["unobserved_accounts"], 0)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            hyperliquid.selection_coverage({"one": Decimal(11)}, totals, {})


class HyperliquidLiquidationTest(SimpleTestCase):
    def test_standard_margin_stays_on_target_dex_while_unified_includes_both(self):
        data = fixture("quicknode/liquidation-history.json.gz")
        position = {
            "user": "trader",
            "coin": "xyz:SP500",
            "clearinghouse": 1,
            "size": 1000,
            "margin": 50,
            "margin_mode": "cross",
            "usdc_balance": -960 * 10**6,
        }
        btc = {
            **position,
            "coin": "BTC",
            "clearinghouse": 0,
            "size": 100000,
            "margin": 20,
            "usdc_balance": -900 * 10**6,
        }
        portfolio = archive.Portfolio(
            {
                "metas": data["metas"],
                "positions": [position, btc],
                "marks": [
                    {"coin": "xyz:SP500", "clearinghouse": 1, "mark_px": 1000000},
                    {"coin": "BTC", "clearinghouse": 0, "mark_px": 10000},
                ],
                "spot": [{"user": "trader", "total": 5 * 10**8}],
            }
        )
        # SP500 contributes $40 equity less $10 maintenance. The BTC
        # clearinghouse adds $100 less $25 only when collateral is shared.
        self.assertEqual(portfolio.buffers(position, False)[0], 30)
        self.assertEqual(portfolio.buffers(position, True)[0], 110)
        self.assertEqual(portfolio.observe(position)["buffers"][3], Decimal("80.3"))

    def test_unsupported_or_ambiguous_market_fails_before_archive_queries(self):
        data = fixture("quicknode/liquidation-history.json.gz")
        with (
            patch.object(archive, "risk_metadata", return_value=data),
            patch.object(archive, "query") as query,
        ):
            for name in ("@123", "xyz:SP500'", "missing"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    archive.Market(name)
            data["metas"][1]["collateralToken"] = None
            with self.assertRaisesRegex(ValueError, "collateral token"):
                archive.Market("xyz:SP500")
            data["metas"][1]["universe"].append({"name": "SOL"})
            with self.assertRaisesRegex(ValueError, "one Hyperliquid"):
                archive.Market("SOL")
            query.assert_not_called()

    def test_tier_boundary_uses_progressive_maintenance(self):
        tiers = [
            {"lowerBound": "0", "maxLeverage": 20},
            {"lowerBound": "1000", "maxLeverage": 10},
        ]
        self.assertEqual(
            hyperliquid.maintenance(Decimal(2), Decimal(1000), tiers), Decimal(75)
        )
        self.assertEqual(
            hyperliquid.maintenance(Decimal(-2), Decimal(500), tiers), Decimal(25)
        )


class PhoenixRiskParametersTest(SimpleTestCase):
    def test_capture_fetches_only_configuration_and_asset_map(self):
        raw = fixture("phoenix/risk-parameters.json.gz")
        observed = pd.Timestamp("2026-11-18T00:00Z")
        received = observed + pd.Timedelta(seconds=5)
        responses = phoenix_risk_responses(raw, observed)
        with (
            patch.object(phoenix_parameters, "rpc", side_effect=responses) as request,
            patch.object(phoenix_parameters, "get_current_time", return_value=received),
        ):
            result = phoenix_parameters.fetch_parameters("BTC")
        calls = request.call_args_list
        self.assertEqual(
            [call.args[0] for call in calls],
            ["getProgramAccounts", "getMultipleAccounts", "getBlockTime"],
        )
        self.assertEqual(
            calls[0].args[1][1]["filters"],
            [
                {
                    "memcmp": {
                        "offset": 0,
                        "bytes": phoenix_parameters.encode58(
                            next(
                                tag
                                for tag, kind in accounts.TAGS.items()
                                if kind == "global_configuration"
                            )
                        ),
                    }
                }
            ],
        )
        self.assertEqual(calls[1].args[1][0], [row["pubkey"] for row in raw["value"]])
        self.assertEqual(calls[1].args[1][1]["minContextSlot"], raw["context"]["slot"])
        self.assertEqual(
            set(result),
            {"slot", "markets", "quote_decimals", "timestamp", "available_at"},
        )
        self.assertEqual(result["timestamp"], observed)
        self.assertEqual(result["available_at"], received)
        self.assertEqual(result["quote_decimals"], 6)
        self.assertEqual(
            result["markets"]["BTC"],
            {
                "asset_id": 1,
                "tick_size": 100,
                "decimals": 4,
                "tiers": [
                    (7350672, 40, 10000),
                    (7350673, 1, 10000),
                    (7350674, 1, 10000),
                    (7350675, 1, 10000),
                ],
                "upnl_factor": 10000,
                "maintenance_factor": 5000,
            },
        )

    def test_case_collisions_cannot_select_a_different_asset(self):
        raw = fixture("phoenix/risk-parameters.json.gz")
        config, asset_map = [
            accounts.account_bytes(row["account"]) for row in raw["value"]
        ]
        ambiguous = asset_map.replace(b"kSHIB\0", b"KBONK\0")
        with self.assertRaisesRegex(ValueError, "exactly one market"):
            accounts.market(ambiguous, "kBONK", 6)
        with (
            patch.object(
                phoenix_parameters, "account_bytes", side_effect=[config, ambiguous]
            ),
            self.assertRaisesRegex(ValueError, "Ambiguous"),
        ):
            phoenix_parameters.decode_parameters(raw, "kBONK")

    def test_missing_mismatched_and_stale_settings_are_rejected(self):
        raw = fixture("phoenix/risk-parameters.json.gz")
        observed = pd.Timestamp("2026-11-18T00:00Z")
        for fault in ("missing", "slot", "identity", "owner", "stale"):
            found = {**raw, "value": raw["value"][:1]}
            result = deepcopy(
                {**raw, "value": [row["account"] for row in raw["value"]]}
            )
            if fault == "missing":
                result["value"][1] = None
            elif fault == "slot":
                result["context"]["slot"] -= 1
            elif fault == "identity":
                result["value"].reverse()
            elif fault == "owner":
                result["value"][1]["owner"] = "invalid"
            with (
                self.subTest(fault=fault),
                patch.object(
                    phoenix_parameters,
                    "rpc",
                    side_effect=[found, result, int(observed.timestamp())],
                ),
                patch.object(
                    phoenix_parameters,
                    "get_current_time",
                    return_value=observed
                    + pd.Timedelta(seconds=600 if fault == "stale" else 5),
                ),
                self.assertRaises(ValueError),
            ):
                phoenix_parameters.fetch_parameters("BTC")


class LiquidationFixture:
    def setUp(self):
        super().setUp()
        self.enterContext(
            override_settings(
                STORAGES={
                    "default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}
                }
            )
        )
        self.symbol = Symbol.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        self.hour = pd.Timestamp("2026-11-21T12:00Z")
        self.state = {
            "version": VERSION,
            "timestamp": self.hour,
            "available_at": self.hour,
            "summary": {
                "version": VERSION,
                "method": archive.METHOD,
                "reference_timestamp": self.hour - pd.Timedelta(minutes=5),
                "available_at": self.hour,
                "long": {"coverage": Decimal("0.5")},
            },
        }


class LiquidationMarketsTest(LiquidationFixture, TestCase):
    def test_spot_and_other_exchanges_skip_exposure_even_on_retry(self):
        with (
            patch.object(archive, "risk_metadata") as metadata,
            patch.object(snapshots, "solana_available", return_value=True),
            patch.object(snapshots, "fetch_parameters") as capture,
            self.assertNumQueries(0),
        ):
            for symbol in (
                Symbol(exchange=Exchange.HYPERLIQUID, api_symbol="@123"),
                Symbol(exchange=Exchange.PHOENIX, api_symbol="SOL"),
                Symbol(
                    exchange=Exchange.BYBIT_LINEAR,
                    api_symbol="SOLUSDT",
                    symbol_type=SymbolType.PERPETUAL,
                ),
            ):
                snapshots.collect_parameters(symbol)
                for retry in (False, True):
                    snapshots.collect_history(
                        symbol,
                        self.hour,
                        self.hour + pd.Timedelta(hours=1),
                        retry=retry,
                    )
            metadata.assert_not_called()
            capture.assert_not_called()

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": "test"})
    def test_non_usdc_market_keeps_ordinary_statistics_without_exposure(self):
        symbol = Symbol.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="flx:TSLA",
            symbol_type=SymbolType.PERPETUAL,
        )
        end = self.hour + pd.Timedelta(hours=1)
        history = pd.DataFrame(
            [{"timestamp": self.hour, "open_interest": 42}]
        ).set_index("timestamp")
        with (
            patch(
                "quant_tick.exchanges.perpetual_stats.get_current_time",
                return_value=end,
            ),
            patch.object(snapshots, "get_current_time", return_value=end),
            patch(
                "quant_tick.exchanges.perpetual_stats.quicknode_market_history",
                return_value=history,
            ),
            patch.object(
                archive,
                "risk_metadata",
                return_value=fixture("quicknode/liquidation-history.json.gz"),
            ),
            patch.object(archive, "query") as query,
        ):
            for retry in (False, True):
                perpetual_stats(symbol, self.hour, end, retry=retry)
        query.assert_not_called()
        row = PerpetualStatsData.objects.get(symbol=symbol)
        self.assertEqual(row.open_interest, 42)
        self.assertNotIn("liquidation_exposure", row.json_data or {})
        self.assertFalse(Checkpoint.objects.exists())

    def test_phoenix_preserves_mixed_case_symbols_and_lot_sizes(self):
        raw = fixture("phoenix/risk-parameters.json.gz")
        asset_map = accounts.account_bytes(raw["value"][1]["account"])
        now = self.hour + pd.Timedelta(minutes=15)
        for requested, name, asset in (
            ("kBONK", "kBONK", 87),
            ("KSHIB", "kSHIB", 88),
            ("kpepe", "kPEPE", 89),
        ):
            with (
                self.subTest(requested=requested),
                patch(
                    "quant_tick.exchanges.perpetual_stats.get_current_time",
                    return_value=now,
                ),
                patch.object(snapshots, "get_current_time", return_value=now),
                patch.object(snapshots, "solana_available", return_value=True),
                patch.object(phoenix_parameters, "get_current_time", return_value=now),
                patch.object(
                    phoenix_parameters,
                    "rpc",
                    side_effect=phoenix_risk_responses(raw, now),
                ),
                patch.object(
                    phoenix_archive,
                    "market_prices",
                    return_value={asset: {"ticks": 10000, "funding": 2}},
                ),
            ):
                symbol = Symbol.objects.create(
                    exchange=Exchange.PHOENIX,
                    api_symbol=requested,
                    symbol_type=SymbolType.PERPETUAL,
                )
                market = accounts.market(asset_map, requested, 6)
                self.assertEqual(market["asset_id"], asset)
                self.assertGreater(market["open_interest_lots"], 0)
                _, replay, _ = phoenix_history_inputs(self.hour)
                replay.update(
                    asset_id=asset,
                    base_lot_decimals=market["base_lot_decimals"],
                    quote_decimals=6,
                    assets={
                        str(asset): {"symbol": name, "tick_size": 100, "decimals": -2}
                    },
                )
                # One lot on each side is 100 base units worth $1 at the mark.
                for user, sign in replay["positions"].items():
                    replay["portfolios"][user] = {
                        "collateral": 80000,
                        "positions": {str(asset): [sign, -sign * 1000000, 2]},
                    }
                PhoenixPositionHistory(symbol).save(self.hour, replay)
                perpetual_stats(symbol, self.hour, now)
                state = Checkpoint.objects.get(
                    symbol=symbol, checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE
                ).read_state()
                self.assertEqual(state["target_symbol"], name)
                self.assertEqual(state["markets"][name]["asset_id"], asset)
                summary = PerpetualStatsData.objects.get(symbol=symbol).json_data[
                    "liquidation_exposure"
                ]
                self.assertEqual(
                    (summary["target_symbol"], summary["target_asset_id"]),
                    (name, asset),
                )
                for side in ("long", "short"):
                    self.assertEqual(summary[side]["4"]["size"], 100)
                    self.assertEqual(summary[side]["4"]["value"], 1)

    def test_phoenix_stresses_only_the_target_with_btc_in_the_same_portfolio(self):
        raw = fixture("phoenix/risk-parameters.json.gz")
        for name, asset, decimals, band in (("SOL", 0, 2, 4), ("SPY", 78, 3, 3)):
            symbol = Symbol.objects.create(
                exchange=Exchange.PHOENIX,
                api_symbol=name,
                symbol_type=SymbolType.PERPETUAL,
            )
            now = self.hour + pd.Timedelta(minutes=15)
            parameters = {
                **phoenix_parameters.decode_parameters(raw, name),
                "timestamp": now,
                "available_at": now,
            }
            _, replay, _ = phoenix_history_inputs(self.hour)
            replay.update(asset_id=asset, base_lot_decimals=decimals, quote_decimals=6)
            replay["assets"] = {
                str(i): {"symbol": key, "decimals": d, "tick_size": tick}
                for i, key, d, tick in (
                    (1, "BTC", 4, 100),
                    (asset, name, decimals, 100 if asset == 0 else 10),
                )
            }
            # Each side holds $100 of the target and $6 of BTC at its entry price.
            for user, sign in replay["positions"].items():
                replay["positions"][user] = sign * 10**decimals
                replay["portfolios"][user] = {
                    "collateral": 5250000,
                    "positions": {
                        "1": [sign, -sign * 6000000, 2],
                        str(asset): [sign * 10**decimals, -sign * 100000000, 3],
                    },
                }
            PhoenixPositionHistory(symbol).save(self.hour, replay)
            prices = {
                1: {"ticks": 60000, "funding": 2},
                asset: {"ticks": 10000, "funding": 3},
            }
            with (
                self.subTest(target=name),
                patch.object(snapshots, "get_current_time", return_value=now),
                patch.object(snapshots, "solana_available", return_value=True),
                patch.object(
                    snapshots, "fetch_parameters", return_value=parameters
                ) as capture,
                patch.object(
                    phoenix_archive, "market_prices", return_value=prices
                ) as marks,
            ):
                for _ in range(2):
                    snapshots.collect_history(symbol, self.hour, now)
                capture.assert_called_once_with(name)
                marks.assert_called_once()
                self.assertEqual(marks.call_args.args[2], {1, asset})
                state = Checkpoint.objects.get(
                    symbol=symbol, checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE
                ).read_state()
                summary = PerpetualStatsData.objects.get(symbol=symbol).json_data[
                    "liquidation_exposure"
                ]
                self.assertEqual(
                    (state["target_symbol"], summary["target_asset_id"]), (name, asset)
                )
                for side in ("long", "short"):
                    self.assertEqual(summary[side][str(band - 1)]["size"], 0)
                    self.assertEqual(summary[side][str(band)]["size"], 1)
                    self.assertEqual(summary[side][str(band)]["value"], 100)
                with self.assertRaisesRegex(ValueError, "target market"):
                    phoenix_archive.fetch_snapshot(
                        self.hour, replay, parameters, target="BTC"
                    )
                parameters["markets"][name]["asset_id"] = 999
                changed = phoenix_archive.fetch_snapshot(
                    self.hour, replay, parameters, target=name
                )
                self.assertEqual(
                    changed["summary"]["long"]["unknown_by_reason"],
                    {"changed_market_identity": 1},
                )
                self.assertIsNone(changed["summary"]["short"]["5"]["size"])

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": "test"})
    def test_hyperliquid_selects_market_using_real_precision_and_margin_tables(self):
        data = fixture("quicknode/liquidation-history.json.gz")
        hour = pd.Timestamp(data["hour"])
        end = hour + pd.Timedelta(hours=1)
        anchor = data["anchor"]
        for name, dex, decimals, margin, long_band, short_band in (
            ("SOL", 0, 2, 54, 2, 2),
            ("xyz:SP500", 1, 3, 50, 4, 3),
        ):
            symbol = Symbol.objects.create(
                exchange=Exchange.HYPERLIQUID,
                api_symbol=name,
                symbol_type=SymbolType.PERPETUAL,
            )
            PerpetualStatsData.objects.create(
                symbol=symbol, frequency=60, timestamp=hour, open_interest=2
            )
            # One unit per side at $1,000, $40 equity. SOL maintenance starts
            # at $25 and SP500 at $10. The stressed mark changes maintenance too.
            common = {**anchor, "clearinghouse": dex, "coin": name, "asset_idx": 2}
            cohort = [
                {
                    **common,
                    "user": "0x" + char * 40,
                    "size": sign * 10**decimals,
                    "margin": margin,
                    "margin_mode": mode,
                    "usdc_balance": -960 * 10**6 if sign == 1 else 0,
                    "isolated_margin_raw": 1040 * 10**6 if sign == -1 else None,
                }
                for char, sign, mode in (("a", 1, "cross"), ("b", -1, "isolated"))
            ]
            totals = {
                "long_size": 10**decimals,
                "short_size": 10**decimals,
                "long_accounts": 1,
                "short_accounts": 1,
            }
            responses = [
                [anchor],
                *[[{"block_number": anchor["block_number"] + 1}]] * 3,
                [totals],
                cohort,
                cohort,
                data["spot_index"],
                [],
                [{**common, "mark_px": 1000 * 10 ** (6 - decimals)}],
            ]
            with (
                self.subTest(target=name),
                patch.object(snapshots, "get_current_time", return_value=end),
                patch(
                    "quant_tick.exchanges.perpetual_stats.get_current_time",
                    return_value=end,
                ),
                patch.object(
                    archive,
                    "risk_metadata",
                    return_value={"metas": data["metas"], "fetched_at": end},
                ),
                patch.object(archive, "query", side_effect=responses) as query,
            ):
                for _ in range(2):
                    call_command(
                        "perpetual_stats",
                        "--code-name",
                        symbol.code_name,
                        "--date-from",
                        hour.strftime("%Y-%m-%d"),
                        "--time-from",
                        hour.strftime("%H:%M"),
                        "--date-to",
                        end.strftime("%Y-%m-%d"),
                        "--time-to",
                        end.strftime("%H:%M"),
                    )
                self.assertEqual(query.call_count, 10)
                self.assertFalse(Checkpoint.objects.filter(symbol=self.symbol).exists())
                for i in (0, 4, 5):
                    self.assertIn(
                        f"clearinghouse={dex} AND coin='{name}'",
                        query.call_args_list[i].args[0],
                    )
                state = Checkpoint.objects.get(symbol=symbol).read_state()
                self.assertEqual(state["target_clearinghouse"], dex)
                row = PerpetualStatsData.objects.get(symbol=symbol)
                summary = row.json_data["liquidation_exposure"]
                self.assertEqual(summary["target_symbol"], name)
                self.assertEqual(row.open_interest, 2)
                for side, band in (("long", long_band), ("short", short_band)):
                    self.assertEqual(summary[side][str(band - 1)]["size"], 0)
                    self.assertEqual(summary[side][str(band)]["size"], 1)
                    self.assertEqual(summary[side][str(band)]["value"], 1000)


class LiquidationCommitTest(LiquidationFixture, FileTransactionTestCase):
    def test_replacement_and_summary_survive_lost_commit_reply(self):
        snapshots.persist(self.symbol, self.state)
        self.state["summary"]["long"]["coverage"] = Decimal("0.9")
        with self.lost_commit_reply():
            snapshots.persist(self.symbol, self.state)
        saved = Checkpoint.objects.get().read_state()
        self.assertEqual(saved["summary"]["long"]["coverage"], "0.9")
        row = PerpetualStatsData.objects.get()
        self.assertEqual(
            row.json_data["liquidation_exposure"]["long"]["coverage"], Decimal("0.9")
        )

    def test_phoenix_parameters_survive_lost_commit_reply_and_retry(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        parameters, _, _ = phoenix_history_inputs(self.hour)
        kind = CheckpointType.PHOENIX_RISK_PARAMETERS
        with self.lost_commit_reply():
            snapshots.persist(self.symbol, parameters, checkpoint_type=kind)
        original = Checkpoint.objects.get()
        snapshots.persist(self.symbol, parameters, checkpoint_type=kind)
        checkpoint = Checkpoint.objects.get()
        self.assertEqual(checkpoint.pk, original.pk)
        self.assertEqual(
            checkpoint.read_state(), json.loads(json.dumps(parameters, default=str))
        )


class LiquidationPersistenceTest(LiquidationFixture, TestCase):
    def test_checkpoint_and_summary_survive_statistics_updates(self):
        snapshots.persist(self.symbol, self.state)
        checkpoint = Checkpoint.objects.get()
        self.assertEqual(checkpoint.timestamp, self.hour)
        self.assertEqual(
            checkpoint.checkpoint_type, CheckpointType.LIQUIDATION_EXPOSURE
        )
        with checkpoint.file_data.open("rb") as source:
            saved = json.loads(gzip.decompress(source.read()))
        self.assertEqual(checkpoint.read_state(), saved)
        self.assertEqual(
            Path(checkpoint.file_data.name).parts[:-1],
            ("test-checkpoints", *self.symbol.upload_path, "liquidation_exposure"),
        )
        row = PerpetualStatsData.objects.get()
        self.assertEqual(row.timestamp, self.hour)
        self.assertEqual(
            json.loads(json.dumps(row.json_data["liquidation_exposure"], default=str)),
            saved["summary"],
        )
        frame = pd.DataFrame(
            [
                {
                    "timestamp": self.hour,
                    "open_interest": Decimal(20),
                    "single_open_interest": Decimal(10),
                    "long_account_ratio": Decimal("0.5"),
                    "short_account_ratio": Decimal("0.5"),
                }
            ]
        )
        PerpetualStatsData.write(
            self.symbol, 60, self.hour, self.hour + pd.Timedelta(hours=1), frame
        )
        self.assertEqual(
            json.loads(
                json.dumps(
                    PerpetualStatsData.objects.get().json_data["liquidation_exposure"],
                    default=str,
                )
            ),
            saved["summary"],
        )

    def test_failed_write_preserves_prior_checkpoint_and_removes_only_new_file(self):
        snapshots.persist(self.symbol, self.state)
        original = Checkpoint.objects.get()
        state = deepcopy(self.state)
        state["timestamp"] += pd.Timedelta(hours=1)
        state["available_at"] += pd.Timedelta(hours=1)
        with (
            patch.object(
                PerpetualStatsData, "save", side_effect=RuntimeError("write failed")
            ),
            self.assertRaisesRegex(RuntimeError, "write failed"),
        ):
            snapshots.persist(self.symbol, state)
        self.assertEqual(Checkpoint.objects.count(), 1)
        self.assertEqual(PerpetualStatsData.objects.count(), 1)
        self.assertTrue(default_storage.exists(original.file_data.name))
        _, files = default_storage.listdir(str(Path(original.file_data.name).parent))
        self.assertEqual(files, [Path(original.file_data.name).name])

    def test_collection_replaces_an_outdated_liquidation_estimate(self):
        snapshots.persist(self.symbol, self.state)
        original = Checkpoint.objects.get()
        original.timestamp = self.hour + pd.Timedelta(minutes=20)
        original.json_data["version"] = VERSION - 1
        original.save()
        row = PerpetualStatsData.objects.get()
        row.json_data["liquidation_exposure"]["version"] = VERSION - 1
        row.save()
        state = deepcopy(self.state)
        state["summary"]["long"]["coverage"] = Decimal("0.9")
        with (
            self.captureOnCommitCallbacks(execute=True),
            patch.object(archive, "Market"),
            patch.object(archive, "anchors", return_value={self.hour: [{}]}),
            patch.object(archive, "fetch_snapshot", return_value=state),
        ):
            snapshots.collect_history(
                self.symbol, self.hour, self.hour + pd.Timedelta(hours=1)
            )
        self.assertFalse(default_storage.exists(original.file_data.name))
        checkpoint = Checkpoint.objects.get()
        self.assertEqual(checkpoint.timestamp, self.hour)
        self.assertNotEqual(checkpoint.pk, original.pk)
        row.refresh_from_db()
        self.assertEqual(
            row.json_data["liquidation_exposure"]["long"]["coverage"], Decimal("0.9")
        )
        self.assertEqual(set(row.json_data), {"liquidation_exposure"})

    def test_liquidation_skips_hours_before_decoded_archive_coverage(self):
        end = archive.HISTORY_START
        start = end - pd.Timedelta(hours=1)
        with patch.object(archive, "anchors") as anchors, self.assertNumQueries(0):
            for retry in (False, True):
                snapshots.collect_history(self.symbol, start, end, retry=retry)
        anchors.assert_not_called()

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": "test"})
    def test_retry_applies_archive_cutoff_only_to_liquidation_estimates(self):
        boundary = pd.Timestamp("2026-09-26T20:00Z")
        start, end = boundary - pd.Timedelta(hours=1), boundary + pd.Timedelta(hours=1)
        state = {
            **self.state,
            "timestamp": boundary,
            "available_at": boundary,
            "summary": {
                **self.state["summary"],
                "reference_timestamp": boundary - pd.Timedelta(minutes=5),
                "available_at": boundary,
            },
        }
        module = "quant_tick.exchanges.perpetual_stats"
        with (
            patch(module + ".get_current_time", return_value=self.hour),
            patch(module + ".perpetual_stats_api") as statistics,
            patch.object(archive, "Market") as market,
            patch.object(archive, "anchors", return_value={boundary: [{}]}) as anchors,
            patch.object(archive, "fetch_snapshot", return_value=state) as fetch,
        ):
            statistics.return_value = pd.DataFrame(
                [{"timestamp": hour, "open_interest": 10} for hour in (start, boundary)]
            ).set_index("timestamp")
            call_command(
                "perpetual_stats",
                "--code-name",
                self.symbol.code_name,
                "--date-from",
                start.strftime("%Y-%m-%d"),
                "--time-from",
                start.strftime("%H:%M"),
                "--date-to",
                end.strftime("%Y-%m-%d"),
                "--time-to",
                end.strftime("%H:%M"),
                "--retry",
            )
        statistics.assert_called_once_with(self.symbol, start, end)
        market.assert_called_once_with("BTC")
        anchors.assert_called_once_with(boundary, end, market.return_value)
        fetch.assert_called_once_with(boundary, {}, market.return_value)
        earlier, current = PerpetualStatsData.objects.order_by("timestamp")
        self.assertEqual((earlier.timestamp, current.timestamp), (start, boundary))
        self.assertEqual((earlier.open_interest, current.open_interest), (10, 10))
        self.assertNotIn("liquidation_exposure", earlier.json_data or {})
        self.assertIn("liquidation_exposure", current.json_data)
        self.assertEqual(Checkpoint.objects.get().timestamp, boundary)

    def test_parameters_survive_estimate_retry_and_failed_replacement(self):
        parameters, _, _ = phoenix_history_inputs(self.hour)
        snapshots.persist(
            self.symbol,
            parameters,
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        )
        parameters_checkpoint = Checkpoint.objects.get()
        snapshots.persist(self.symbol, self.state)
        estimate = Checkpoint.objects.get(
            checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE
        )
        state = deepcopy(self.state)
        state["summary"]["long"]["coverage"] = Decimal("0.9")
        with (
            patch.object(
                PerpetualStatsData, "save", side_effect=RuntimeError("write failed")
            ),
            self.assertRaises(RuntimeError),
        ):
            snapshots.persist(self.symbol, state)
        self.assertTrue(default_storage.exists(estimate.file_data.name))
        with self.captureOnCommitCallbacks(execute=True):
            snapshots.persist(self.symbol, state)
            snapshots.persist(
                self.symbol,
                parameters,
                checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
            )
        self.assertFalse(default_storage.exists(estimate.file_data.name))
        self.assertTrue(default_storage.exists(parameters_checkpoint.file_data.name))
        self.assertEqual(
            Checkpoint.objects.filter(
                checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS
            ).count(),
            1,
        )
        row = PerpetualStatsData.objects.get()
        self.assertEqual(
            row.json_data["liquidation_exposure"]["long"]["coverage"], Decimal("0.9")
        )
        self.assertEqual(set(row.json_data), {"liquidation_exposure"})

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": "test"})
    def test_command_retries_late_indexed_history_and_collection_resumes(self):
        data = fixture("quicknode/liquidation-history.json.gz")
        hour = pd.Timestamp(data["hour"])
        available = hour + pd.Timedelta(days=18)
        now = available + pd.Timedelta(hours=1)
        for row in (
            data["anchor"],
            *data["cohort"],
            *data["positions"],
            *data["spot"],
            *data["marks"],
            *data["spot_index"],
        ):
            row["indexed_at"] = available.isoformat()
        for stamp in (hour, hour + pd.Timedelta(hours=1)):
            PerpetualStatsData.objects.create(
                symbol=self.symbol,
                frequency=60,
                timestamp=stamp,
                open_interest=10,
                json_data={"trade_position_flow_validated": True},
            )
        state = deepcopy(self.state)
        state["timestamp"] = hour + pd.Timedelta(hours=1)
        snapshots.persist(self.symbol, state)
        completed = Checkpoint.objects.get()
        original = completed.read_state()
        responses = [
            [data["anchor"]],
            *[[{"block_number": data["anchor"]["block_number"] + 1}]] * 3,
            [data["totals"]],
            data["cohort"],
            data["positions"],
            data["spot_index"],
            data["spot"],
            data["marks"],
        ]
        module = "quant_tick.exchanges.perpetual_stats"
        with (
            patch(module + ".get_current_time", return_value=now),
            patch(module + ".perpetual_stats_api") as statistics,
            patch.object(snapshots, "get_current_time", return_value=now),
            patch.object(archive, "get_current_time", return_value=now),
            patch.object(archive, "ACCOUNT_LIMIT", 10),
            patch.object(
                archive,
                "risk_metadata",
                return_value={
                    "metas": data["metas"],
                    "fetched_at": data["metadata_fetched_at"],
                },
            ),
            patch.object(archive, "query") as query,
        ):
            query.side_effect = [*responses[:4], RuntimeError("request interrupted")]
            with self.assertRaisesRegex(RuntimeError, "request interrupted"):
                perpetual_stats(self.symbol, hour, hour + pd.Timedelta(hours=2))
            self.assertEqual(Checkpoint.objects.count(), 1)
            self.assertEqual(completed.read_state(), original)
            query.reset_mock(side_effect=True)
            query.side_effect = responses
            # The ordinary command fills missing exposure and then makes no more
            # requests on resume. Neither run repeats completed flow collection.
            for _ in range(2):
                perpetual_stats(self.symbol, hour, hour + pd.Timedelta(hours=2))
                self.assertEqual(query.call_count, 10)
                statistics.assert_not_called()
            statistics.return_value = pd.DataFrame(
                [{"timestamp": hour, "open_interest": Decimal(10)}]
            )
            end = hour + pd.Timedelta(hours=1)
            for missing_margin in (True, False):
                previous = Checkpoint.objects.get(symbol=self.symbol, timestamp=hour)
                query.reset_mock(side_effect=True)
                current = deepcopy(responses)
                if missing_margin:
                    for row in (*current[5], *current[6]):
                        for key in (
                            "global_asset_idx",
                            "local_asset_idx",
                            "margin_mode",
                            "leverage",
                            "isolated_margin_raw",
                        ):
                            row[key] = None
                query.side_effect = current
                statistics.reset_mock()
                with self.captureOnCommitCallbacks(execute=True):
                    call_command(
                        "perpetual_stats",
                        "--code-name",
                        self.symbol.code_name,
                        "--date-from",
                        hour.strftime("%Y-%m-%d"),
                        "--time-from",
                        hour.strftime("%H:%M"),
                        "--date-to",
                        end.strftime("%Y-%m-%d"),
                        "--time-to",
                        end.strftime("%H:%M"),
                        "--retry",
                    )
                statistics.assert_called_once_with(self.symbol, hour, end)
                self.assertEqual(query.call_count, 10)
                self.assertFalse(default_storage.exists(previous.file_data.name))
                if missing_margin:
                    saved = Checkpoint.objects.get(timestamp=hour).read_state()
                    summary = PerpetualStatsData.objects.get(timestamp=hour).json_data[
                        "liquidation_exposure"
                    ]
                    for side in ("long", "short"):
                        self.assertEqual(summary[side]["coverage"], 0)
                        self.assertEqual(
                            json.loads(json.dumps(summary[side], default=str)),
                            saved["summary"][side],
                        )
                        self.assertIsNone(summary[side]["already"]["size"])
                        self.assertIsNone(summary[side]["1"]["size"])
        self.assertEqual(Checkpoint.objects.count(), 2)
        self.assertEqual(completed.read_state(), original)
        repaired = Checkpoint.objects.get(symbol=self.symbol, timestamp=hour)
        saved = repaired.read_state()
        for value in (
            repaired.json_data["available_at"],
            saved["available_at"],
            saved["summary"]["available_at"],
        ):
            self.assertEqual(pd.Timestamp(value), available)
        self.assertEqual(pd.Timestamp(saved["collected_at"]), now)
        self.assertEqual(pd.Timestamp(saved["timestamp"]), hour)
        for user, values in data["expected"].items():
            self.assertEqual(saved["observations"][user]["buffers"], values)
        for row in PerpetualStatsData.objects.all():
            self.assertEqual(row.open_interest, 10)
            self.assertTrue(row.json_data["trade_position_flow_validated"])
            if row.timestamp == hour:
                self.assertEqual(
                    json.loads(
                        json.dumps(row.json_data["liquidation_exposure"], default=str)
                    ),
                    saved["summary"],
                )

    def test_phoenix_history_uses_replayed_cohort_and_recorded_parameter_evidence(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        parameters, replay, _ = phoenix_history_inputs(self.hour)
        writer = PhoenixPositionHistory(self.symbol)
        writer.save(self.hour, replay)
        with (
            patch.object(
                snapshots,
                "get_current_time",
                return_value=self.hour + pd.Timedelta(hours=2),
            ),
            patch.object(snapshots, "solana_available", return_value=True),
            patch.object(
                snapshots, "fetch_parameters", return_value=parameters
            ) as fetch_parameters,
            patch.object(phoenix_archive, "fetch_snapshot", return_value=None) as fetch,
        ):
            snapshots.collect_history(
                self.symbol, self.hour, self.hour + pd.Timedelta(hours=1), retry=True
            )
            fetch_parameters.assert_called_once()
            self.assertEqual(fetch.call_args.args[1], replay)
            self.assertEqual(
                pd.Timestamp(fetch.call_args.args[2]["timestamp"]),
                parameters["timestamp"],
            )
            later = self.hour + pd.Timedelta(hours=1)
            writer.save(later, replay)
            snapshots.collect_history(
                self.symbol, later, later + pd.Timedelta(hours=1), retry=True
            )
            fetch_parameters.assert_called_once()
            self.assertEqual(fetch.call_args.args[0], later)
            self.assertEqual(fetch.call_args.args[1], replay)
            self.assertEqual(
                pd.Timestamp(fetch.call_args.args[2]["timestamp"]),
                parameters["timestamp"],
            )

    def test_phoenix_current_estimate_and_retry_observe_the_same_hour_boundary(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        reference, replay, prices = phoenix_history_inputs(self.hour)
        module = "quant_tick.exchanges.perpetual_stats"
        now = reference["available_at"]
        frame = pd.DataFrame(
            [
                {
                    "timestamp": self.hour - pd.Timedelta(hours=1),
                    "open_interest": Decimal(2),
                    "open_interest_value": Decimal(2000),
                }
            ]
        )

        def commit(write_statistics):
            # The boundary cohort becomes available only after position replay.
            writer = PhoenixPositionHistory(self.symbol)
            writer.pending = [(self.hour, replay)]
            writer.commit(write_statistics)

        with (
            patch(module + ".get_current_time", return_value=now) as clock,
            patch.object(
                snapshots, "get_current_time", side_effect=lambda: clock.return_value
            ),
            patch.object(
                phoenix_archive,
                "get_current_time",
                side_effect=lambda: clock.return_value,
            ),
            patch.object(snapshots, "solana_available", return_value=True),
            patch.object(snapshots, "fetch_parameters", return_value=reference),
            patch.object(
                phoenix_archive,
                "market_prices",
                return_value=prices,
            ),
            patch(module + ".solana_available", return_value=True),
            patch(module + ".PhoenixPositionHistory") as history,
            patch(module + ".perpetual_stats_api", return_value=frame),
        ):
            history.return_value.commit.side_effect = commit
            summaries = []
            for start, end, retry, collected_at in (
                (self.hour - pd.Timedelta(hours=1), now, False, now),
                (self.hour, now, True, now),
                (
                    self.hour,
                    self.hour + pd.Timedelta(hours=1),
                    True,
                    now + pd.Timedelta(hours=2),
                ),
            ):
                clock.return_value = collected_at
                perpetual_stats(self.symbol, start, end, retry=retry)
                row = PerpetualStatsData.objects.get(
                    symbol=self.symbol, timestamp=self.hour
                )
                summary = row.json_data["liquidation_exposure"]
                self.assertEqual(
                    pd.Timestamp(summary["reference_timestamp"]), self.hour
                )
                self.assertEqual(summary["long"]["already"]["size"], 0)
                self.assertEqual(pd.Timestamp(summary["available_at"]), collected_at)
                summaries.append(
                    {k: v for k, v in summary.items() if k != "available_at"}
                )
            self.assertEqual(summaries[0], summaries[1])
            self.assertEqual(summaries[1], summaries[2])
        reference_checkpoint = Checkpoint.objects.get(
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS
        )
        self.assertEqual(reference_checkpoint.timestamp, now)
        self.assertEqual(
            pd.Timestamp(reference_checkpoint.read_state()["timestamp"]),
            now,
        )

    @patch.dict(os.environ, {"QUICKNODE_SOLANA_URL": "https://quicknode.test/test"})
    def test_phoenix_missing_history_recovers_on_ordinary_and_explicit_retries(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        reference, replay, prices = phoenix_history_inputs(self.hour)
        snapshots.persist(
            self.symbol,
            reference,
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        )
        PhoenixPositionHistory(self.symbol).save(self.hour, replay)
        for retry, initial in (
            (False, {}),
            (True, {}),
            (False, {1: {"ticks": 1000}}),
        ):
            with (
                self.subTest(retry=retry),
                patch.object(
                    snapshots,
                    "get_current_time",
                    return_value=self.hour + pd.Timedelta(hours=1),
                ),
                patch.object(
                    phoenix_archive,
                    "get_current_time",
                    return_value=self.hour + pd.Timedelta(hours=1),
                ),
                patch.object(
                    phoenix_archive,
                    "market_prices",
                    side_effect=[initial, prices],
                ) as request,
            ):
                snapshots.collect_history(
                    self.symbol,
                    self.hour,
                    self.hour + pd.Timedelta(hours=1),
                    retry=True,
                )
                row = PerpetualStatsData.objects.get(
                    symbol=self.symbol, timestamp=self.hour
                )
                self.assertEqual(
                    row.json_data["liquidation_exposure"]["long"]["coverage"],
                    0,
                )
                self.assertTrue(row.json_data["liquidation_exposure"]["retryable"])
                snapshots.collect_history(
                    self.symbol,
                    self.hour,
                    self.hour + pd.Timedelta(hours=1),
                    retry=retry,
                )
                row.refresh_from_db()
                self.assertEqual(
                    row.json_data["liquidation_exposure"]["long"]["coverage"],
                    1,
                )
                self.assertFalse(row.json_data["liquidation_exposure"]["retryable"])
                self.assertEqual(request.call_count, 2)
                snapshots.collect_history(
                    self.symbol, self.hour, self.hour + pd.Timedelta(hours=1)
                )
                self.assertEqual(request.call_count, 2)

    def test_archive_history_tries_older_usable_anchors(self):
        data = fixture("quicknode/liquidation-history.json.gz")
        hour = pd.Timestamp(data["hour"])
        older = data["anchor"]
        newer = {
            **older,
            "block_number": int(older["block_number"]) + 1,
            "snapshot_time": hour - pd.Timedelta(minutes=5),
            "indexed_at": hour - pd.Timedelta(minutes=4),
        }
        future = deepcopy(data)
        for key in ("positions", "spot", "marks", "cohort"):
            for row in future[key]:
                row["block_number"] = newer["block_number"]
                row["snapshot_time"] = newer["snapshot_time"]
                row["indexed_at"] = newer["indexed_at"]
        future["spot"][0].update(
            snapshot_time=hour + pd.Timedelta(seconds=1),
            indexed_at=hour + pd.Timedelta(seconds=2),
        )
        future["spot_index"][0]["indexed_at"] = hour + pd.Timedelta(seconds=2)
        index = [[newer, older], *[[{"block_number": newer["block_number"] + 1}]] * 3]
        inputs = [
            [data["totals"]],
            data["cohort"],
            data["positions"],
            data["spot_index"],
            data["spot"],
            data["marks"],
        ]
        unbalanced = {
            **data["totals"],
            "long_size": str(Decimal(data["totals"]["long_size"]) - 1),
        }
        empty = {**data["totals"], "long_size": 0, "short_size": 0}
        rejected = {
            "future": [
                [future["totals"]],
                future["cohort"],
                future["positions"],
                future["spot_index"],
                future["spot"],
                future["marks"],
            ],
            "unbalanced": [[unbalanced]],
            "empty": [[empty]],
        }
        with (
            patch.object(
                snapshots, "get_current_time", return_value=hour + pd.Timedelta(hours=1)
            ),
            patch.object(archive, "ACCOUNT_LIMIT", 10),
            patch.object(
                archive,
                "risk_metadata",
                return_value={
                    "metas": data["metas"],
                    "fetched_at": data["metadata_fetched_at"],
                },
            ),
            patch.object(archive, "query") as query,
        ):
            for reason, bad_inputs in rejected.items():
                with (
                    self.subTest(reason=reason),
                    self.captureOnCommitCallbacks(execute=True),
                ):
                    query.reset_mock(side_effect=True)
                    query.side_effect = [*index, *bad_inputs, *inputs]
                    snapshots.collect_history(
                        self.symbol, hour, hour + pd.Timedelta(hours=1), retry=True
                    )
                    estimate = Checkpoint.objects.get(
                        checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE
                    )
                    self.assertEqual(estimate.read_state()["anchor"], data["anchor"])
                    self.assertEqual(query.call_count, 10 + len(bad_inputs))
            previous = estimate.read_state()
            row = PerpetualStatsData.objects.get()
            previous_summary = row.json_data
            query.reset_mock(side_effect=True)
            query.side_effect = [*index, [unbalanced], [empty]]
            snapshots.collect_history(
                self.symbol, hour, hour + pd.Timedelta(hours=1), retry=True
            )
            row.refresh_from_db()
            self.assertEqual(query.call_count, 6)
            self.assertEqual(row.json_data, previous_summary)
            self.assertEqual(Checkpoint.objects.get().pk, estimate.pk)
            self.assertEqual(estimate.read_state(), previous)

    @patch.dict(os.environ, {"QUICKNODE_SOLANA_URL": "https://quicknode.test/test"})
    def test_phoenix_prices_are_bulk_reads_and_retry_fetches_fresh_inputs(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        reference, replay, prices = phoenix_history_inputs(self.hour)
        start, end = (
            self.hour - pd.Timedelta(hours=1),
            self.hour + pd.Timedelta(hours=1),
        )
        snapshots.persist(
            self.symbol,
            reference,
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        )
        for hour in (start, self.hour):
            PhoenixPositionHistory(self.symbol).save(hour, replay)
            PerpetualStatsData.objects.update_or_create(
                symbol=self.symbol,
                frequency=60,
                timestamp=hour,
                defaults={
                    "open_interest": 2,
                    "open_interest_value": 2000,
                    "json_data": {
                        "cohort_replay_validated": True,
                        "cohort_replay_version": 2,
                        "trade_position_flow_validated": True,
                    },
                },
            )
        module = "quant_tick.exchanges.perpetual_stats"
        now = self.hour + pd.Timedelta(hours=2)
        with (
            patch(module + ".get_current_time", return_value=now),
            patch.object(snapshots, "get_current_time", return_value=now),
            patch.object(phoenix_archive, "get_current_time", return_value=now),
            patch(module + ".solana_available", return_value=True),
            patch(module + ".PhoenixPositionHistory") as history,
            patch(
                module + ".perpetual_stats_api", return_value=pd.DataFrame()
            ) as fetch,
            patch.object(
                phoenix_archive,
                "market_prices",
                side_effect=[
                    prices,
                    prices,
                    {1: {"ticks": 980, "funding": 2}},
                    {1: {"ticks": 980, "funding": 2}},
                ],
            ) as request,
        ):
            history.return_value.commit.side_effect = lambda write: write()
            for retry, calls, exposed in ((False, 2, 0), (True, 4, 1)):
                perpetual_stats(self.symbol, start, end, retry=retry)
                self.assertEqual(request.call_count, calls)
                if not retry:
                    fetch.assert_not_called()
                for row in PerpetualStatsData.objects.in_range(
                    self.symbol, 60, start, end
                ):
                    self.assertEqual(
                        row.json_data["liquidation_exposure"]["long"]["2"]["size"],
                        exposed,
                    )

    @patch.dict(os.environ, {"QUICKNODE_SOLANA_URL": ""})
    def test_phoenix_native_collection_with_saved_checkpoints_and_no_solana(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        parameters, replay, _ = phoenix_history_inputs(self.hour)
        replay.update(
            price_history_address="1" * 32,
            price_history_head={"slot": 100, "signature": "saved-signature"},
            snapshot_slot=100,
        )
        position = PhoenixPositionHistory(self.symbol).save(self.hour, replay)
        snapshots.persist(
            self.symbol,
            parameters,
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        )
        settings_checkpoint = Checkpoint.objects.get(
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS
        )
        snapshots.persist(self.symbol, self.state)
        estimate = Checkpoint.objects.get(
            checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE
        )
        frame = pd.DataFrame(
            [
                {
                    "timestamp": self.hour,
                    "open_interest": Decimal(2),
                    "open_interest_value": Decimal(2000),
                }
            ]
        )
        with (
            patch(
                "quant_tick.exchanges.perpetual_stats.perpetual_stats_api",
                return_value=frame,
            ),
            patch(
                "quant_tick.exchanges.perpetual_stats.PhoenixPositionHistory"
            ) as history,
        ):
            perpetual_stats(
                self.symbol, self.hour, self.hour + pd.Timedelta(hours=1), retry=True
            )
            history.assert_not_called()
        row = PerpetualStatsData.objects.get(symbol=self.symbol, timestamp=self.hour)
        self.assertEqual(row.open_interest, 2)
        self.assertEqual(
            set(Checkpoint.objects.values_list("pk", flat=True)),
            {position.pk, settings_checkpoint.pk, estimate.pk},
        )
        self.assertEqual(
            Checkpoint.objects.get(pk=estimate.pk).read_state(), estimate.read_state()
        )
        self.assertTrue(default_storage.exists(settings_checkpoint.file_data.name))

    def test_checkpoint_deletion_only_removes_file_after_commit(self):
        snapshots.persist(self.symbol, self.state)
        checkpoint = Checkpoint.objects.get()
        name = checkpoint.file_data.name
        with self.assertRaises(RuntimeError), transaction.atomic():
            checkpoint.delete()
            raise RuntimeError("rollback")
        self.assertTrue(Checkpoint.objects.filter(file_data=name).exists())
        self.assertTrue(default_storage.exists(name))
        with self.captureOnCommitCallbacks(execute=True):
            Checkpoint.objects.only("pk").delete()
            self.assertTrue(default_storage.exists(name))
        self.assertFalse(default_storage.exists(name))

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": "test"})
    def test_current_and_historical_estimates_use_the_same_collector(self):
        module = "quant_tick.exchanges.perpetual_stats"
        with (
            patch(
                module + ".get_current_time",
                return_value=self.hour + pd.Timedelta(minutes=5),
            ),
            patch(module + ".perpetual_stats_api", return_value=pd.DataFrame()),
            patch(
                module + ".price_context", return_value={"price_timestamp": self.hour}
            ),
            patch(module + ".collect_liquidation_parameters") as collect,
            patch(module + ".collect_liquidation_history") as history,
        ):
            perpetual_stats(
                self.symbol, self.hour - pd.Timedelta(hours=1), self.hour, retry=True
            )
            collect.assert_not_called()
            history.assert_called_once_with(
                self.symbol,
                self.hour - pd.Timedelta(hours=1),
                self.hour,
                retry=True,
                assert_lease_owned=None,
            )
            perpetual_stats(self.symbol, self.hour, self.hour + pd.Timedelta(minutes=5))
            collect.assert_called_once_with(self.symbol, assert_lease_owned=None)
            self.assertEqual(history.call_count, 2)
            history.assert_called_with(
                self.symbol,
                self.hour,
                self.hour + pd.Timedelta(minutes=5),
                retry=False,
                assert_lease_owned=None,
            )


class RecoverableLiquidationTest(SimpleTestCase):
    def test_archive_spot_balances_cross_midnight_before_observation_validation(self):
        data = fixture("quicknode/liquidation-history.json.gz")
        for cutoff, anchor_offset, spot_offset, delay in (
            ("2026-11-30T00:00Z", -1, 0, 0),
            ("2026-11-30T00:00Z", -1, 0, 1),
            ("2026-12-01T00:00Z", -1, 0, 0),
            ("2026-12-01T00:00Z", -1, 0, 1),
            ("2026-12-01T00:00Z", 0, 0, 0),
            ("2026-12-01T00:00Z", -1, 1, 2),
        ):
            with (
                self.subTest(
                    cutoff=cutoff,
                    anchor_offset=anchor_offset,
                    spot_offset=spot_offset,
                    delay=delay,
                ),
                closing(sqlite3.connect(":memory:")) as database,
            ):
                current = deepcopy(data)
                hour = pd.Timestamp(cutoff)
                before = hour - pd.Timedelta(seconds=1)
                for key in ("cohort", "positions", "spot", "marks"):
                    for row in current[key]:
                        row["snapshot_time"] = before.strftime("%Y-%m-%d %H:%M:%S.%f")
                        row["indexed_at"] = hour.strftime("%Y-%m-%d %H:%M:%S.%f")
                current["anchor"].update(
                    snapshot_time=(
                        hour + pd.Timedelta(seconds=anchor_offset)
                    ).isoformat(),
                    indexed_at=hour.isoformat(),
                )
                current["spot"][0].update(
                    snapshot_time=(hour + pd.Timedelta(seconds=spot_offset)).strftime(
                        "%Y-%m-%d %H:%M:%S.%f"
                    ),
                    indexed_at=(hour + pd.Timedelta(seconds=delay)).strftime(
                        "%Y-%m-%d %H:%M:%S.%f"
                    ),
                )
                database.row_factory = sqlite3.Row
                columns = ",".join(current["spot"][0])
                database.execute(f"CREATE TABLE {archive.TABLES[1]} ({columns})")
                database.executemany(
                    f"INSERT INTO {archive.TABLES[1]} VALUES (?,?,?,?,?,?,?,?)",
                    [tuple(row.values()) for row in current["spot"]],
                )
                responses = iter(
                    [
                        [current["totals"]],
                        current["cohort"],
                        current["positions"],
                        current["marks"],
                    ]
                )

                def query(sql, responses=responses):
                    # Execute the actual spot WHERE clause, including any date filter.
                    if archive.TABLES[1] in sql:
                        return [dict(row) for row in database.execute(sql)]
                    return next(responses)

                with (
                    patch.object(archive, "ACCOUNT_LIMIT", 10),
                    patch.object(archive, "query", side_effect=query),
                    patch.object(
                        archive,
                        "risk_metadata",
                        return_value={"metas": data["metas"], "fetched_at": hour},
                    ),
                ):
                    result = archive.fetch_snapshot(
                        hour, current["anchor"], archive.Market("BTC")
                    )
                if spot_offset > 0:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result["spot"], current["spot"])
                    self.assertEqual(
                        result["available_at"], hour + pd.Timedelta(seconds=delay)
                    )
                    for user, values in data["expected"].items():
                        self.assertEqual(
                            result["observations"][user]["buffers"],
                            list(map(Decimal, values)),
                        )

    def test_bounded_archive_fetch_matches_research_fixture_and_rejects_incomplete_inputs(
        self,
    ):
        data = fixture("quicknode/liquidation-history.json.gz")
        hour = pd.Timestamp(data["hour"])
        for fault in (
            None,
            "staggered",
            "unbalanced",
            "empty_census",
            "missing_spot",
            "late",
            "stale",
            "future",
            "block",
            "user",
            "index_before_snapshot",
            "duplicate",
            "missing_margin_fields",
        ):
            current = deepcopy(data)
            if fault == "missing_margin_fields":
                for row in (*current["cohort"], *current["positions"]):
                    for key in (
                        "global_asset_idx",
                        "local_asset_idx",
                        "margin_mode",
                        "leverage",
                        "isolated_margin_raw",
                    ):
                        row[key] = None
            # Rows from one block can be timestamped across several seconds.
            for key in ("cohort", "positions", "spot", "marks"):
                for row in current[key]:
                    row["snapshot_time"] = (
                        pd.Timestamp(row["snapshot_time"])
                        + pd.Timedelta(
                            seconds=1 if row.get("clearinghouse") == 0 else -1
                        )
                    ).isoformat()
            if fault == "late":
                current["spot_index"][0]["indexed_at"] = (
                    hour + pd.Timedelta(seconds=1)
                ).isoformat()
            elif fault == "unbalanced":
                current["totals"]["long_size"] = str(
                    Decimal(current["totals"]["long_size"]) - 1
                )
            elif fault == "empty_census":
                current["totals"].update(long_size=0, short_size=0)
            elif fault == "stale":
                current["marks"][0]["snapshot_time"] = (
                    hour - archive.MAX_AGE - pd.Timedelta(seconds=1)
                ).isoformat()
            elif fault == "future":
                current["spot"][0]["snapshot_time"] = (
                    hour + pd.Timedelta(seconds=1)
                ).isoformat()
                current["spot"][0]["indexed_at"] = current["spot"][0]["snapshot_time"]
            elif fault == "block":
                current["positions"][0]["block_number"] += 1
            elif fault == "user":
                current["spot"][0]["user"] = "0x" + "0" * 40
            elif fault == "index_before_snapshot":
                current["marks"][0]["indexed_at"] = (
                    pd.Timestamp(current["marks"][0]["snapshot_time"])
                    - pd.Timedelta(milliseconds=1)
                ).isoformat()
            elif fault == "missing_spot":
                current["spot_index"][0]["rows"] = 0
            elif fault == "duplicate":
                current["positions"].append(current["positions"][0])
            elif fault is None:
                current = deepcopy(data)
            responses = [
                [current["totals"]],
                current["cohort"],
                current["positions"],
                current["spot_index"],
                current["spot"],
                current["marks"],
            ]
            with (
                self.subTest(fault=fault),
                patch.object(archive, "ACCOUNT_LIMIT", 10),
                patch.object(
                    archive,
                    "risk_metadata",
                    return_value={
                        "metas": data["metas"],
                        "fetched_at": data["metadata_fetched_at"],
                    },
                ),
                patch.object(archive, "query", side_effect=responses) as query,
            ):
                market = archive.Market("BTC")
                if fault in ("duplicate", "block", "user", "index_before_snapshot"):
                    with self.assertRaisesRegex(ValueError, "duplicate|mixed"):
                        archive.fetch_snapshot(hour, data["anchor"], market)
                    continue
                result = archive.fetch_snapshot(hour, data["anchor"], market)
            for call in query.call_args_list:
                self.assertIn("LIMIT", call.args[0])
            if fault in ("unbalanced", "empty_census"):
                self.assertEqual(query.call_count, 1)
            if fault == "missing_margin_fields":
                self.assertEqual(query.call_count, 6)
                for observed in result["observations"].values():
                    self.assertEqual(observed["unknown"], "missing_margin_mode")
                    self.assertNotIn("buffers", observed)
                for side in ("long", "short"):
                    summary = result["summary"][side]
                    self.assertEqual(summary["coverage"], 0)
                    self.assertEqual(
                        summary["unknown_by_reason"],
                        {"missing_margin_mode": summary["observed_size"]},
                    )
                    for band in ("already", "1", "2", "3", "4", "5"):
                        self.assertIsNone(summary[band]["size"])
            elif fault not in (None, "staggered", "late"):
                self.assertIsNone(result)
            else:
                if fault == "late":
                    self.assertEqual(
                        result["available_at"], hour + pd.Timedelta(seconds=1)
                    )
                for user, values in data["expected"].items():
                    self.assertEqual(
                        result["observations"][user]["buffers"],
                        list(map(Decimal, values)),
                    )

    def test_phoenix_summary_requires_an_explicit_target(self):
        hour = pd.Timestamp("2026-11-29T12:00Z")
        parameters, replay, prices = phoenix_history_inputs(hour)
        with patch.object(phoenix_archive, "market_prices", return_value=prices):
            state = phoenix_archive.fetch_snapshot(
                hour, replay, parameters, target="BTC"
            )
        for key in ("target_symbol", "target_asset_id"):
            incomplete = state.copy()
            del incomplete[key]
            with self.subTest(missing=key), self.assertRaisesRegex(KeyError, key):
                phoenix_archive.summarize_state(incomplete)

    def test_phoenix_equity_includes_other_markets_funding_and_profit_discount(self):
        hour = pd.Timestamp("2026-11-29T12:00Z")
        parameters, replay, prices = phoenix_history_inputs(hour)
        markets = parameters["markets"]
        markets["ALT"] = {**markets["BTC"], "upnl_factor": 5000}
        replay["assets"]["2"] = {"symbol": "ALT", "tick_size": 1, "decimals": 0}
        account = replay["portfolios"]["01" * 32]
        account["positions"]["2"] = [2, -180, 7]
        prices[2] = {"ticks": 100, "funding": 10}
        converted = phoenix_archive.replayed_account(
            account, replay["assets"], prices, markets, 0
        )
        # Cash 60 + unrealized ALT profit 20 - unsettled ALT funding 6.
        self.assertEqual(converted["equity"], 74)
        observed = phoenix_archive.observe(converted, markets, 0, target="BTC")
        # Half the initial margin: 25 BTC + 5 ALT; discount half of ALT's profit.
        self.assertEqual(observed["buffers"][0], 34)
        state = {
            "target_symbol": "BTC",
            "target_asset_id": replay["asset_id"],
            "sizes": {"account": "1"},
            "accounts": {"account": converted},
            "markets": markets,
            "quote_decimals": 0,
            "reference_timestamp": hour,
            "parameters_timestamp": hour + pd.Timedelta(days=14),
            "available_at": hour + pd.Timedelta(days=14),
            "input_source": "solana_portfolio_replay",
        }
        result = phoenix_archive.summarize_state(state)
        self.assertFalse(result["summary"]["parameters_observed_before_hour"])
        self.assertFalse(result["summary"]["historical_availability_verified"])

    def test_hyperliquid_balances_isolated_margin_and_both_stress_directions(self):
        for sign in (1, -1):
            btc = {
                "user": "a",
                "clearinghouse": 0,
                "coin": "BTC",
                "size": sign,
                "margin": 0,
                "margin_mode": None,
                "global_asset_idx": 0,
                "local_asset_idx": 0,
                "usdc_balance": (80 - sign * 1000) * 10**6,
            }
            model = archive.Portfolio(
                {
                    "metas": [
                        {
                            "collateralToken": 0,
                            "universe": [{"name": "BTC", "szDecimals": 0}],
                            "marginTables": [],
                        }
                    ],
                    "marks": [
                        {"clearinghouse": 0, "coin": "BTC", "mark_px": 1000 * 10**6}
                    ],
                    "positions": [btc],
                    "spot": [{"user": "a", "total": 20 * 10**8}],
                }
            )
            result = model.observe(btc)
            expected = [
                Decimal(100)
                + Decimal(sign) * (Decimal(1000) * (1 - Decimal(sign * b) / 100) - 1000)
                - Decimal(1000) * (1 - Decimal(sign * b) / 100) / 40
                for b in range(6)
            ]
            self.assertEqual(result["buffers"], expected)
            btc["margin_mode"] = "isolated"
            btc["isolated_margin_raw"] = (80 - sign * 1000) * 10**6
            self.assertEqual(model.observe(btc)["buffers"][0], Decimal(55))
            btc["isolated_margin_raw"] = None
            self.assertEqual(model.observe(btc), {"unknown": "missing_isolated_margin"})
            btc["margin_mode"] = None
            for key in ("global_asset_idx", "local_asset_idx"):
                btc[key] = None
                self.assertEqual(model.observe(btc), {"unknown": "missing_margin_mode"})
                btc[key] = 0
            self.assertEqual(model.observe(btc)["buffers"], expected)
            other = {**btc, "coin": "ETH", "global_asset_idx": None}
            model.positions["a"].append(other)
            self.assertEqual(model.observe(btc), {"unknown": "missing_margin_mode"})
            other["margin_mode"] = "isolated"
            self.assertEqual(model.observe(btc)["buffers"], expected)
            model.marks.clear()
            self.assertIn("unknown", model.observe(btc))

    def test_archive_anchor_waits_for_tables_and_checks_observation_time(self):
        hour = pd.Timestamp("2026-11-29T12:00Z")
        with patch.object(
            archive,
            "risk_metadata",
            return_value=fixture("quicknode/liquidation-history.json.gz"),
        ):
            market = archive.Market("BTC")
        row = {
            "block_number": 100,
            "snapshot_time": hour - pd.Timedelta(minutes=5),
            "indexed_at": hour - pd.Timedelta(minutes=3),
        }
        older = {
            "block_number": 90,
            "snapshot_time": hour - pd.Timedelta(minutes=20),
            "indexed_at": hour - pd.Timedelta(minutes=18),
        }
        expired = {
            "block_number": 80,
            "snapshot_time": hour - pd.Timedelta(minutes=31),
            "indexed_at": hour - pd.Timedelta(minutes=30),
        }
        for blocks, indexed, expected in (
            ((101, 101, 101), row["indexed_at"], [100, 90]),
            ((101, 100, 101), row["indexed_at"], [90]),
            ((101, 101, 101), hour + pd.Timedelta(seconds=1), [100, 90]),
            ((101, 101, 101), hour + pd.Timedelta(days=18), [100, 90]),
            ((101, 90, 101), row["indexed_at"], []),
        ):
            with patch.object(
                archive,
                "query",
                side_effect=[
                    [{**row, "indexed_at": indexed}, older, expired],
                    *[[{"block_number": b}] for b in blocks],
                ],
            ):
                self.assertEqual(
                    [
                        candidate["block_number"]
                        for candidate in archive.anchors(
                            hour, hour + pd.Timedelta(hours=1), market
                        ).get(hour, [])
                    ],
                    expected,
                )

    def test_phoenix_history_requires_complete_matching_portfolio_inputs(self):
        hour = pd.Timestamp("2026-11-29T12:00Z")
        parameters, replay, prices = phoenix_history_inputs(hour)
        for sign in (1, -1):
            account = {"collateral": 60, "positions": {"1": [sign, -sign * 1000, 2]}}

            def calculate(account=account):
                return phoenix_archive.replayed_account(
                    account, replay["assets"], prices, parameters["markets"], 0
                )

            expected = {
                "equity": Decimal(60),
                "positions": {
                    "BTC": {"size": sign, "quote": -sign * 1000, "ticks": 1000}
                },
            }
            self.assertEqual(calculate(), expected)
            buffers = phoenix_archive.observe(
                expected, parameters["markets"], 0, target="BTC"
            )["buffers"]
            self.assertGreater(buffers[0], 0)
            self.assertLess(buffers[-1], 0)
            # A spot cap with zero balance is not unsupported exposure.
            account["positions"][str(0xFFFF0000)] = [0, 1000, 0]
            self.assertEqual(calculate(), expected)
            account["positions"][str(0xFFFF0000)][0] = 1
            self.assertEqual(calculate()["unknown"], "unsupported_spot_collateral")
            del account["positions"][str(0xFFFF0000)]
            account["positions"]["1"][2] = None
            self.assertEqual(calculate()["unknown"], "missing_funding_basis")
            account["positions"]["1"][2] = 2
            mark = prices.pop(1)
            self.assertEqual(calculate()["unknown"], "incomplete_portfolio_inputs")
            prices[1] = mark
            replay["assets"]["1"]["tick_size"] = 2
            self.assertEqual(calculate()["unknown"], "changed_market_units")
            replay["assets"]["1"]["tick_size"] = 1
