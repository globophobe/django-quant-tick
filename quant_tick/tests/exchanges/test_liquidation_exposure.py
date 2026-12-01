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
from quant_tick.exchanges.quicknode import liquidation as archive
from quant_tick.models import Checkpoint, PerpetualStatsData, Symbol


def fixture(name):
    path = Path(__file__).parents[1] / "fixtures" / name
    return json.loads(gzip.decompress(path.read_bytes()))


def phoenix_history_inputs(hour):
    user = "01" * 32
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
    replay = {"positions": {user: 1}, "base_lot_decimals": 0}
    clock = {
        "timestamp": int(hour.timestamp()),
        "startTime": int(hour.timestamp()) - 3600,
        "endTime": int(hour.timestamp()) - 1,
    }
    equity = [{**clock, "value": 60, "spotCollaterals": None}]
    positions = [
        {
            "symbol": "BTC",
            "tickSize": 1,
            "baseDecimals": 0,
            "points": [
                {**clock, "baseLots": 1, "virtualQuoteLots": -1000, "markPrice": 1000}
            ],
        }
    ]
    return parameters, replay, equity, positions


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
        responses = [
            {**raw, "value": raw["value"][:1]},
            {**raw, "value": [row["account"] for row in raw["value"]]},
            int(observed.timestamp()),
        ]
        with (
            patch.object(phoenix_parameters, "rpc", side_effect=responses) as request,
            patch.object(phoenix_parameters, "get_current_time", return_value=received),
        ):
            result = phoenix_parameters.fetch_parameters()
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
                phoenix_parameters.fetch_parameters()


class LiquidationPersistenceTest(TestCase):
    def setUp(self):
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

    def test_retry_replaces_old_rich_checkpoint_after_success(self):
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

    def test_parameters_survive_estimate_retry_and_failed_replacement(self):
        parameters, _, _, _ = phoenix_history_inputs(self.hour)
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

    def test_history_retry_is_independent_of_existing_statistics(self):
        PerpetualStatsData.objects.create(
            symbol=self.symbol, frequency=60, timestamp=self.hour, open_interest=10
        )
        state = deepcopy(self.state)
        state.update(timestamp=self.hour, available_at=self.hour)
        state["summary"].update(method=archive.METHOD, version=VERSION)
        with (
            patch.object(
                snapshots,
                "get_current_time",
                return_value=self.hour + pd.Timedelta(hours=1),
            ),
            patch.object(archive, "anchors", return_value={self.hour: [{}, {}]}),
            patch.object(archive, "fetch_snapshot", return_value=state) as fetch,
        ):
            for retry, count in ((False, 1), (False, 1), (True, 2)):
                snapshots.collect_history(
                    self.symbol,
                    self.hour,
                    self.hour + pd.Timedelta(hours=1),
                    retry=retry,
                )
                self.assertEqual(fetch.call_count, count)
        self.assertEqual(Checkpoint.objects.count(), 1)

    def test_phoenix_history_uses_replayed_cohort_and_recorded_parameter_evidence(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        parameters, _, _, _ = phoenix_history_inputs(self.hour)
        replay = Checkpoint.objects.create(
            symbol=self.symbol,
            checkpoint_type=CheckpointType.PHOENIX_POSITIONS,
            timestamp=self.hour,
            json_data={"positions": {"old_account": 1}},
        )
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
            self.assertEqual(fetch.call_args.args[1], replay.json_data)
            self.assertEqual(
                pd.Timestamp(fetch.call_args.args[2]["timestamp"]),
                parameters["timestamp"],
            )
            replay.timestamp += pd.Timedelta(hours=1)
            replay.save()
            snapshots.collect_history(
                self.symbol, self.hour, self.hour + pd.Timedelta(hours=2), retry=True
            )
            fetch_parameters.assert_called_once()
            self.assertEqual(fetch.call_args.args[1], replay.json_data)
            self.assertEqual(
                pd.Timestamp(fetch.call_args.args[2]["timestamp"]),
                parameters["timestamp"],
            )

    def test_phoenix_current_estimate_and_retry_observe_the_same_hour_boundary(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        reference, replay, equity, positions = phoenix_history_inputs(self.hour)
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
            Checkpoint.objects.get_or_create(
                symbol=self.symbol,
                checkpoint_type=CheckpointType.PHOENIX_POSITIONS,
                timestamp=self.hour,
                defaults={"json_data": replay},
            )
            write_statistics()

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
                "get_phoenix_response",
                side_effect=[equity, positions] * 3,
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

    def test_phoenix_missing_history_recovers_on_ordinary_and_explicit_retries(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        reference, replay, equity, positions = phoenix_history_inputs(self.hour)
        snapshots.persist(
            self.symbol,
            reference,
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        )
        Checkpoint.objects.create(
            symbol=self.symbol,
            checkpoint_type=CheckpointType.PHOENIX_POSITIONS,
            timestamp=self.hour,
            json_data=replay,
        )
        for retry, initial in (
            (False, []),
            (True, []),
            (False, [{**equity[0], "timestamp": 0}]),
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
                    "get_phoenix_response",
                    side_effect=[initial, positions, equity, positions],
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
                self.assertEqual(request.call_count, 4)
                snapshots.collect_history(
                    self.symbol, self.hour, self.hour + pd.Timedelta(hours=1)
                )
                self.assertEqual(request.call_count, 4)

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
        late = deepcopy(data)
        for key in ("positions", "spot", "marks", "cohort"):
            for row in late[key]:
                row["block_number"] = newer["block_number"]
                row["snapshot_time"] = newer["snapshot_time"]
                row["indexed_at"] = newer["indexed_at"]
        late["spot_index"][0]["indexed_at"] = hour + pd.Timedelta(seconds=1)
        responses = [
            [newer, older],
            *[[{"block_number": newer["block_number"] + 1}]] * 3,
            *[
                [item["totals"]] if key == "totals" else item[key]
                for item in (late, data)
                for key in (
                    "totals",
                    "cohort",
                    "positions",
                    "spot_index",
                    "spot",
                    "marks",
                )
            ],
        ]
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
            patch.object(archive, "query", side_effect=responses) as query,
        ):
            snapshots.collect_history(self.symbol, hour, hour + pd.Timedelta(hours=1))
        estimate = Checkpoint.objects.get(
            checkpoint_type=CheckpointType.LIQUIDATION_EXPOSURE
        )
        self.assertEqual(estimate.read_state()["anchor"], data["anchor"])
        self.assertEqual(query.call_count, 16)

    def test_phoenix_daily_pages_are_shared_across_chunks_but_refreshed_next_run(self):
        self.symbol.exchange = Exchange.PHOENIX
        self.symbol.save()
        reference, replay, equity, positions = phoenix_history_inputs(self.hour)
        start, end = (
            self.hour - pd.Timedelta(hours=1),
            self.hour + pd.Timedelta(hours=1),
        )
        equity.append(
            {
                **equity[0],
                **{
                    key: equity[0][key] - 3600
                    for key in ("timestamp", "startTime", "endTime")
                },
            }
        )
        point = positions[0]["points"][0]
        positions[0]["points"].append(
            {
                **point,
                **{
                    key: point[key] - 3600
                    for key in ("timestamp", "startTime", "endTime")
                },
            }
        )
        snapshots.persist(
            self.symbol,
            reference,
            checkpoint_type=CheckpointType.PHOENIX_RISK_PARAMETERS,
        )
        for hour in (start, self.hour):
            Checkpoint.objects.create(
                symbol=self.symbol,
                checkpoint_type=CheckpointType.PHOENIX_POSITIONS,
                timestamp=hour,
                json_data=replay,
            )
            PerpetualStatsData.objects.update_or_create(
                symbol=self.symbol,
                frequency=60,
                timestamp=hour,
                defaults={
                    "open_interest": 2,
                    "open_interest_value": 2000,
                    "json_data": {
                        "cohort_replay_validated": True,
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
                "get_phoenix_response",
                side_effect=[
                    equity,
                    positions,
                    [{**point, "value": 40} for point in equity],
                    positions,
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
    def test_archive_spot_balances_cross_midnight_before_availability_validation(self):
        data = fixture("quicknode/liquidation-history.json.gz")
        for cutoff, anchor_offset, delay in (
            ("2026-11-30T00:00Z", -1, 0),
            ("2026-11-30T00:00Z", -1, 1),
            ("2026-12-01T00:00Z", -1, 0),
            ("2026-12-01T00:00Z", -1, 1),
            ("2026-12-01T00:00Z", 0, 0),
        ):
            with (
                self.subTest(cutoff=cutoff, anchor_offset=anchor_offset, delay=delay),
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
                    snapshot_time=hour.strftime("%Y-%m-%d %H:%M:%S.%f"),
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
                    result = archive.fetch_snapshot(hour, current["anchor"])
                if delay:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result["spot"], current["spot"])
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
            "missing_spot",
            "late",
            "stale",
            "future",
            "block",
            "user",
            "index_before_snapshot",
            "duplicate",
        ):
            current = deepcopy(data)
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
                if fault in ("duplicate", "block", "user", "index_before_snapshot"):
                    with self.assertRaisesRegex(ValueError, "duplicate|mixed"):
                        archive.fetch_snapshot(hour, data["anchor"])
                    continue
                result = archive.fetch_snapshot(hour, data["anchor"])
            for call in query.call_args_list:
                self.assertIn("LIMIT", call.args[0])
            if fault not in (None, "staggered"):
                self.assertIsNone(result)
            else:
                for user, values in data["expected"].items():
                    self.assertEqual(
                        result["observations"][user]["buffers"],
                        list(map(Decimal, values)),
                    )

    def test_phoenix_native_hourly_fixture_uses_boundary_values_and_raw_lot_units(self):
        data = fixture("phoenix/liquidation-history.json.gz")
        parameters = phoenix_parameters.decode_parameters(
            fixture("phoenix/risk-parameters.json.gz")
        )
        markets, quote_decimals = parameters["markets"], parameters["quote_decimals"]
        hour = pd.Timestamp("2026-11-17T12:00Z")
        account = phoenix_archive.historical_account(
            data["equity"], data["positions"], hour, Decimal("-12.3281"), markets
        )
        result = phoenix_archive.observe(account, markets, quote_decimals)
        self.assertEqual(result["price"], Decimal(64973))
        self.assertEqual(
            result["buffers"],
            list(
                map(
                    Decimal,
                    (
                        "44277.286555",
                        "36163.855742",
                        "28050.424930",
                        "19936.994117",
                        "11836.045506",
                        "3722.614694",
                    ),
                )
            ),
        )
        state = {
            "sizes": {"account": "-12.3281"},
            "accounts": {"account": account},
            "markets": markets,
            "quote_decimals": quote_decimals,
            "reference_timestamp": hour,
            "parameters_timestamp": hour + pd.Timedelta(days=14),
            "available_at": hour + pd.Timedelta(days=14),
            "input_source": "native_history",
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
            model.marks.clear()
            self.assertIn("unknown", model.observe(btc))

    def test_archive_anchor_waits_for_tables_and_observation_availability(self):
        hour = pd.Timestamp("2026-11-29T12:00Z")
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
            ((101, 101, 101), hour + pd.Timedelta(seconds=1), [90]),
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
                            hour, hour + pd.Timedelta(hours=1)
                        ).get(hour, [])
                    ],
                    expected,
                )

    def test_phoenix_history_requires_complete_matching_portfolio_inputs(self):
        markets = {
            "BTC": {
                "tick_size": 1,
                "decimals": 0,
                "tiers": [(1000, 20, 0)] * 4,
                "upnl_factor": 10000,
                "maintenance_factor": 5000,
            }
        }
        hour = pd.Timestamp("2026-11-29T12:00Z")
        clock = {
            "timestamp": int(hour.timestamp()),
            "startTime": int(hour.timestamp()) - 3600,
            "endTime": int(hour.timestamp()) - 1,
        }
        for sign in (1, -1):
            native = [
                {
                    "symbol": "BTC",
                    "tickSize": 1,
                    "baseDecimals": 0,
                    "points": [
                        {
                            **clock,
                            "baseLots": sign,
                            "virtualQuoteLots": -sign * 1000,
                            "markPrice": 1000,
                        }
                    ],
                }
            ]
            values = [{**clock, "value": 60, "spotCollaterals": None}]
            historical = phoenix_archive.historical_account(
                values, native, hour, Decimal(sign), markets
            )
            expected = {
                "equity": Decimal(60),
                "positions": {
                    "BTC": {"size": sign, "quote": -sign * 1000, "ticks": 1000}
                },
            }
            self.assertEqual(historical, expected)
            buffers = phoenix_archive.observe(historical, markets, 0)["buffers"]
            self.assertGreater(buffers[0], 0)
            self.assertLess(buffers[-1], 0)
            self.assertIn(
                "unknown",
                phoenix_archive.historical_account(
                    values, native, hour, Decimal(2 * sign), markets
                ),
            )
            self.assertIn(
                "unknown",
                phoenix_archive.historical_account(
                    [], native, hour, Decimal(sign), markets
                ),
            )
            values[0]["spotCollaterals"] = [{"asset": "BTC"}]
            self.assertEqual(
                phoenix_archive.historical_account(
                    values, native, hour, Decimal(sign), markets
                )["unknown"],
                "unsupported_spot_collateral",
            )
