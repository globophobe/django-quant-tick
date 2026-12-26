from datetime import UTC, datetime
from decimal import Decimal
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow.parquet as pq
from django.core.management import call_command
from django.db import OperationalError
from django.test import TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.models import (
    Candle,
    CandleData,
    ExchangeCandleData,
    FundingData,
    PerpetualStatsData,
    Symbol,
    TimeBasedCandle,
)


class AtomicExportTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        symbol = Symbol.objects.create(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        candle = TimeBasedCandle.objects.create(
            symbol=symbol, json_data={"window": "1h", "source_data": "raw_data"}
        )
        cls.timestamps = [datetime(year, 1, 1, tzinfo=UTC) for year in (2024, 2025)]
        for timestamp in cls.timestamps:
            prices = dict.fromkeys(("open", "high", "low", "close"), Decimal(100))
            CandleData.objects.create(
                candle=candle,
                timestamp=timestamp,
                volume=100,
                buy_volume=100,
                notional=1,
                buy_notional=1,
                ticks=1,
                buy_ticks=1,
                **prices,
            )
            ExchangeCandleData.objects.create(
                symbol=symbol, timestamp=timestamp, frequency=60, **prices
            )
            FundingData.objects.create(
                symbol=symbol, timestamp=timestamp, funding_rate=Decimal("0.0001")
            )
            PerpetualStatsData.objects.create(
                symbol=symbol, timestamp=timestamp, frequency=60, open_interest=100
            )

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.directory / "history.parquet"

    def export(self, command, **options):
        self.stdout = StringIO()
        with patch(
            f"quant_tick.management.commands.{command}.get_output_path",
            return_value=str(self.output),
        ):
            call_command(command, stdout=self.stdout, **options)

    def assert_preserved(self, previous):
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertEqual(list(self.directory.iterdir()), [self.output])
        self.assertNotIn("Exported ", self.stdout.getvalue())

    def test_only_a_complete_export_replaces_the_previous_file(self):
        for command in (
            "export_candles",
            "export_exchange_candles",
            "export_funding",
            "export_perpetual_stats",
        ):
            with self.subTest(command=command):
                self.export(command, date_to="2025-01-01")
                previous = self.output.read_bytes()
                self.assertEqual(pq.read_metadata(self.output).num_rows, 1)
                self.export(command, date_from="2026-01-01", date_to="2026-02-01")
                self.assert_preserved(previous)
                with (
                    patch.object(
                        pq.ParquetWriter,
                        "write_table",
                        side_effect=OSError("disk full"),
                    ),
                    self.assertRaisesRegex(OSError, "disk full"),
                ):
                    self.export(command)
                self.assert_preserved(previous)
                self.export(command)
                table = pq.read_table(self.output)
                self.assertEqual(table["timestamp"].to_pylist(), self.timestamps)
                self.assertIn("Exported 2", self.stdout.getvalue())
                self.assertEqual(list(self.directory.iterdir()), [self.output])

    def test_database_failure_after_a_written_year_preserves_all_years(self):
        self.export("export_candles")
        previous = self.output.read_bytes()
        read = Candle.get_candle_data

        def disconnect(candle, timestamp_from, timestamp_to):
            if timestamp_from.year == 2025:
                raise OperationalError("connection lost")
            return read(candle, timestamp_from, timestamp_to)

        with (
            patch.object(Candle, "get_candle_data", disconnect),
            self.assertRaisesRegex(OperationalError, "connection lost"),
        ):
            self.export("export_candles")
        self.assertIn("2024: 1 candles", self.stdout.getvalue())
        self.assert_preserved(previous)

    def test_close_and_replace_failures_preserve_the_previous_file(self):
        self.export("export_funding", date_to="2025-01-01")
        previous = self.output.read_bytes()
        close = pq.ParquetWriter.close

        def fail_close(writer):
            close(writer)
            raise OSError("failed to close")

        with (
            patch.object(pq.ParquetWriter, "close", fail_close),
            self.assertRaisesRegex(OSError, "failed to close"),
        ):
            self.export("export_funding")
        self.assert_preserved(previous)
        with (
            patch.object(Path, "replace", side_effect=OSError("failed to replace")),
            self.assertRaisesRegex(OSError, "failed to replace"),
        ):
            self.export("export_funding")
        self.assert_preserved(previous)

    def test_interrupt_during_first_export_leaves_no_partial_file(self):
        with (
            patch.object(
                pq.ParquetWriter, "write_table", side_effect=KeyboardInterrupt
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.export("export_perpetual_stats")
        self.assertEqual(list(self.directory.iterdir()), [])
