from datetime import UTC, datetime
from decimal import Decimal

from django.db import connection
from django.db.migrations.executor import MigrationExecutor
from django.test import TransactionTestCase

from quant_tick.models import CandleData

RELEASE_025 = [("quant_tick", "0014_remove_variance_and_split_exchange_tasks")]


class StorageMigrationTest(TransactionTestCase):
    def test_exchange_task_split_retires_only_obsolete_scheduler_state(self):
        old = [("quant_tick", "0013_trade_paths_and_candle_indexes")]
        executor = MigrationExecutor(connection)
        executor.migrate(old)
        apps = executor.loader.project_state(old).apps
        states = apps.get_model("quant_tick", "TaskState").objects
        market = {"exchange": "hyperliquid", "api_symbol": "BTC"}
        try:
            trades = states.create(
                task_type="aggregate_trades", recent_error_count=2, **market
            )
            states.create(
                task_type="fetch_exchange_data", recent_error_count=1, **market
            )
            executor = MigrationExecutor(connection)
            executor.migrate(RELEASE_025)
            self.assertEqual(list(states.values_list("pk", flat=True)), [trades.pk])

            apps = executor.loader.project_state(RELEASE_025).apps
            upgraded = apps.get_model("quant_tick", "TaskState").objects
            for task in (
                "fetch_funding",
                "fetch_exchange_candles",
                "fetch_perpetual_stats",
            ):
                upgraded.create(task_type=task, recent_error_count=1, **market)
            MigrationExecutor(connection).migrate(old)
            self.assertEqual(list(states.values_list("pk", flat=True)), [trades.pk])
            trades.refresh_from_db()
            self.assertEqual(trades.recent_error_count, 2)
        finally:
            executor = MigrationExecutor(connection)
            executor.migrate(executor.loader.graph.leaf_nodes("quant_tick"))

    def test_upgrade_from_0012_preserves_candles_and_updates_storage_schema(self):
        old = [("quant_tick", "0012_phoenix_risk_parameters")]
        new = [("quant_tick", "0013_trade_paths_and_candle_indexes")]
        executor = MigrationExecutor(connection)
        executor.migrate(old)
        apps = executor.loader.project_state(old).apps
        names = (
            "Symbol",
            "Candle",
            "CandleCache",
            "CandleData",
            "TradeData",
            "ExchangeCandleData",
        )
        models = {name: apps.get_model("quant_tick", name) for name in names}
        start = datetime(2026, 1, 5, tzinfo=UTC)
        try:
            symbol = models["Symbol"].objects.create(
                code_name="migration-symbol",
                exchange="hyperliquid",
                api_symbol="BTC",
                symbol_type="perpetual",
            )
            candle = models["Candle"].objects.create(
                code_name="migration-candle",
                symbol=symbol,
                date_from=start.date(),
                json_data={"sample_type": "ticks", "target_value": 3},
            )
            models["CandleCache"].objects.create(
                candle=candle,
                timestamp=start,
                frequency=1440,
                json_data={
                    "sample_value": 2,
                    "next": {
                        "timestamp": start,
                        "open": Decimal(40),
                        "close": Decimal(50),
                        "ticks": 2,
                    },
                },
            )
            totals = {
                "volume": 60,
                "buy_volume": 60,
                "notional": 3,
                "buy_notional": 3,
                "ticks": 3,
                "buy_ticks": 3,
            }
            for opening, closing in ((10, 30), (40, 50)):
                models["CandleData"].objects.create(
                    candle=candle,
                    timestamp=start,
                    open=opening,
                    close=closing,
                    high=closing,
                    low=opening,
                    realized_variance=Decimal("0.04"),
                    **totals,
                )
            trade = models["TradeData"].objects.create(
                symbol=symbol,
                timestamp=start,
                frequency=1440,
                ok=True,
                raw_data="raw/existing.parquet",
                aggregated_data="aggregated/existing.parquet",
                filtered_data="filtered/existing.parquet",
                json_data={"candle": {"ticks": 8, "notional": Decimal(8)}},
            )
            models["ExchangeCandleData"].objects.create(
                symbol=symbol,
                timestamp=start,
                frequency=60,
                open=100,
                high=110,
                low=90,
                close=105,
                json_data={"_native_close": "2026-01-05T01:00:02+00:00"},
            )
            before = {
                name: list(model.objects.order_by("pk").values())
                for name, model in models.items()
            }
            executor = MigrationExecutor(connection)
            executor.migrate(new)
            apps = executor.loader.project_state(new).apps
            for name, rows in before.items():
                with self.subTest(model=name):
                    self.assertEqual(
                        list(
                            apps.get_model("quant_tick", name)
                            .objects.order_by("pk")
                            .values()
                        ),
                        rows,
                    )

            new_row = apps.get_model("quant_tick", "CandleData").objects.create(
                candle_id=candle.pk, timestamp=start, **totals
            )
            legacy_row = models["CandleData"].objects.get(pk=new_row.pk)
            self.assertIsNone(legacy_row.realized_variance)

            upgraded_trade = apps.get_model("quant_tick", "TradeData")
            row = upgraded_trade.objects.get(pk=trade.pk)
            for field in ("raw_data", "aggregated_data", "filtered_data"):
                self.assertEqual(upgraded_trade._meta.get_field(field).max_length, 1024)
                setattr(row, field, field + "/" + "a" * 900 + ".parquet")
            row.save()
            row.refresh_from_db()
            self.assertGreater(len(row.raw_data.name), 255)
            with connection.cursor() as cursor:
                for table, index in (
                    ("quant_tick_candle_cache", "candle_cache_series_time"),
                    ("quant_tick_exchange_candle_data", "exchange_candle_native_close"),
                ):
                    self.assertTrue(
                        connection.introspection.get_constraints(cursor, table)[index][
                            "index"
                        ]
                    )
                columns = connection.introspection.get_table_description(
                    cursor, "quant_tick_candle"
                )
            self.assertNotIn("rebuild_from", {column.name for column in columns})

            previous = apps.get_model("quant_tick", "CandleData")
            retained = list(previous.objects.order_by("pk").values())
            for item in retained:
                del item["realized_variance"]

            MigrationExecutor(connection).migrate(RELEASE_025)
            with connection.cursor() as cursor:
                columns = connection.introspection.get_table_description(
                    cursor, CandleData._meta.db_table
                )
            self.assertNotIn("realized_variance", {column.name for column in columns})
            self.assertEqual(list(CandleData.objects.order_by("pk").values()), retained)
            CandleData.objects.create(candle_id=candle.pk, timestamp=start, **totals)

            # Reversal restores the column for old readers without recovering values.
            MigrationExecutor(connection).migrate(new)
            self.assertEqual(
                list(previous.objects.values_list("realized_variance", flat=True)),
                [None] * (len(retained) + 1),
            )
        finally:
            executor = MigrationExecutor(connection)
            executor.migrate(executor.loader.graph.leaf_nodes("quant_tick"))
