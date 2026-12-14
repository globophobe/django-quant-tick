from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
from django.test import TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.exchanges.api import exchange_candles
from quant_tick.models import ExchangeCandleData

from ..base import BaseSymbolTest


class ExchangeCandleDataTest(BaseSymbolTest, TestCase):
    def test_local_fetch_metadata_survives_the_repeated_hour(self):
        zone = ZoneInfo("America/New_York")
        start = datetime(2026, 11, 1, 1, tzinfo=zone, fold=0)
        end = datetime(2026, 11, 1, 1, tzinfo=zone, fold=1)
        for utc in (False, True):
            with self.subTest(utc=utc):
                symbol = self.get_symbol(api_symbol=f"fold-{utc}")
                lower = start.astimezone(UTC) if utc else start
                upper = end.astimezone(UTC) if utc else end
                frame = pd.DataFrame(
                    [{"open": 100, "high": 100, "low": 100, "close": 100}],
                    index=pd.DatetimeIndex([start.astimezone(UTC)], name="timestamp"),
                )
                frame.attrs.update(fetched_from=lower, fetched_until=upper)
                ExchangeCandleData.write(symbol, 60, lower, upper, frame)
                row = ExchangeCandleData.objects.get(symbol=symbol)
                self.assertEqual(
                    pd.Timestamp(row.json_data["_fetched_from"]), start.astimezone(UTC)
                )
                self.assertEqual(
                    pd.Timestamp(row.json_data["_fetched_until"]), end.astimezone(UTC)
                )
                with patch("quant_tick.exchanges.api.exchange_candles_api") as fetch:
                    exchange_candles(symbol, lower, upper, resolution=60)
                fetch.assert_not_called()

    def test_direct_retry_uses_elapsed_time_across_dst_changes(self):
        lord_howe = ZoneInfo("Australia/Lord_Howe")
        new_york = ZoneInfo("America/New_York")
        for start, end, expected in (
            (
                datetime(2026, 10, 4, 1, 30, tzinfo=lord_howe),
                datetime(2026, 10, 4, 2, 30, tzinfo=lord_howe),
                1,
            ),
            (
                datetime(2026, 11, 1, 1, tzinfo=new_york, fold=0),
                datetime(2026, 11, 1, 1, tzinfo=new_york, fold=1),
                0,
            ),
        ):
            for utc in (False, True):
                with self.subTest(start=start, utc=utc):
                    symbol = self.get_symbol()
                    opening = start.astimezone(UTC)
                    frame = pd.DataFrame(
                        [
                            {
                                "timestamp": opening,
                                "open": 100,
                                "high": 100,
                                "low": 100,
                                "close": 100,
                            }
                        ]
                    )
                    ExchangeCandleData.write(
                        symbol, 60, opening, opening + pd.Timedelta("1h"), frame
                    )
                    ExchangeCandleData.write(
                        symbol,
                        60,
                        opening if utc else start,
                        end.astimezone(UTC) if utc else end,
                        frame.iloc[:0],
                    )
                    self.assertEqual(
                        ExchangeCandleData.objects.filter(symbol=symbol).count(),
                        expected,
                    )
                    symbol.delete()

    def test_write_replaces_exchange_candles_for_frequency(self):
        symbol = self.get_symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 25, 2, tzinfo=UTC)
        data = pd.DataFrame(
            [
                {
                    "timestamp": timestamp_from,
                    "open": Decimal(1),
                    "high": Decimal(2),
                    "low": Decimal("0.5"),
                    "close": Decimal("1.5"),
                    "notional": Decimal(10),
                    "trades": 5,
                },
                {
                    "timestamp": timestamp_from + pd.Timedelta("1h"),
                    "open": Decimal(2),
                    "high": Decimal(3),
                    "low": Decimal("1.5"),
                    "close": Decimal("2.5"),
                    "notional": Decimal(11),
                },
            ]
        )

        ExchangeCandleData.write(symbol, 60, timestamp_from, timestamp_to, data)
        ExchangeCandleData.write(
            symbol, 60, timestamp_from, timestamp_to, data.iloc[:1]
        )

        rows = list(ExchangeCandleData.objects.filter(symbol=symbol))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].timestamp, timestamp_from)
        self.assertEqual(rows[0].notional, Decimal(10))
        self.assertEqual(rows[0].json_data["trades"], 5)

    def test_write_rejects_lost_lease_before_replacing_rows(self):
        symbol = self.get_symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = timestamp_from + pd.Timedelta("1h")
        original = pd.DataFrame(
            [
                {
                    "timestamp": timestamp_from,
                    "open": Decimal(1),
                    "high": Decimal(2),
                    "low": Decimal("0.5"),
                    "close": Decimal("1.5"),
                }
            ]
        )
        replacement = original.assign(close=Decimal("1.75"))
        ExchangeCandleData.write(symbol, 60, timestamp_from, timestamp_to, original)

        def reject_lease():
            type(symbol).objects.filter(pk=symbol.pk).update(api_symbol="stale-write")
            raise RuntimeError("lease ownership lost")

        with self.assertRaisesRegex(RuntimeError, "ownership lost"):
            ExchangeCandleData.write(
                symbol,
                60,
                timestamp_from,
                timestamp_to,
                replacement,
                assert_lease_owned=reject_lease,
            )

        symbol.refresh_from_db()
        self.assertEqual(symbol.api_symbol, "BTC")
        self.assertEqual(
            ExchangeCandleData.objects.get(
                symbol=symbol,
                timestamp=timestamp_from,
                frequency=60,
            ).close,
            Decimal("1.5"),
        )

    def test_write_skips_incomplete_exchange_candles(self):
        symbol = self.get_symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 25, 1, 30, tzinfo=UTC)
        data = pd.DataFrame(
            [
                {
                    "timestamp": timestamp_from,
                    "open": Decimal(1),
                    "high": Decimal(2),
                    "low": Decimal("0.5"),
                    "close": Decimal("1.5"),
                    "notional": Decimal(10),
                },
                {
                    "timestamp": timestamp_from + pd.Timedelta("1h"),
                    "open": Decimal(2),
                    "high": Decimal(3),
                    "low": Decimal("1.5"),
                    "close": Decimal("2.5"),
                    "notional": Decimal(11),
                },
            ]
        )

        ExchangeCandleData.write(symbol, 60, timestamp_from, timestamp_to, data)

        rows = list(ExchangeCandleData.objects.filter(symbol=symbol))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].timestamp, timestamp_from)

        # A completed later observation remains readable when retry ends inside it.
        ExchangeCandleData.write(
            symbol, 60, timestamp_from, timestamp_from + pd.Timedelta("2h"), data
        )
        later = ExchangeCandleData.objects.get(
            symbol=symbol, timestamp=timestamp_from + pd.Timedelta("1h")
        )
        malformed = ExchangeCandleData.objects.create(
            symbol=symbol,
            timestamp=timestamp_from + pd.Timedelta("45min"),
            frequency=60,
            open=999,
            high=999,
            low=999,
            close=999,
        )
        ExchangeCandleData.write(
            symbol,
            60,
            timestamp_from,
            timestamp_to,
            data.iloc[:1],
            offset_minutes=0,
        )
        self.assertTrue(ExchangeCandleData.objects.filter(pk=later.pk).exists())
        self.assertFalse(ExchangeCandleData.objects.filter(pk=malformed.pk).exists())

    def test_write_preserves_partial_native_candles_without_an_explicit_grid(self):
        symbol = self.get_symbol(exchange=Exchange.DERIBIT)
        start = pd.Timestamp("2026-01-01T00:00Z")
        data = pd.DataFrame(
            [
                {
                    "timestamp": start + pd.Timedelta(hours=hour),
                    "open": Decimal(100),
                    "high": Decimal(102),
                    "low": Decimal(99),
                    "close": Decimal(101),
                }
                for hour in (8, 32)
            ]
        )
        ExchangeCandleData.write(
            symbol, 1440, start, start + pd.Timedelta(days=3), data
        )
        later = ExchangeCandleData.objects.get(
            symbol=symbol, timestamp=start + pd.Timedelta(hours=32)
        )

        ExchangeCandleData.write(
            symbol, 1440, start, start + pd.Timedelta(days=2), data
        )

        self.assertTrue(ExchangeCandleData.objects.filter(pk=later.pk).exists())
        self.assertEqual(ExchangeCandleData.objects.filter(symbol=symbol).count(), 2)
