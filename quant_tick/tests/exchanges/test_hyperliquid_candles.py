import os
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.exchanges.api import exchange_candles, exchange_candles_api
from quant_tick.exchanges.hyperliquid.candles import (
    get_hyperliquid_frequency,
    get_hyperliquid_interval,
    hyperliquid_candles,
)
from quant_tick.models import ExchangeCandleData

from ..base import BaseSymbolTest


class HyperliquidCandleTest(SimpleTestCase):
    def setUp(self):
        super().setUp()
        for patcher in (
            patch.dict(os.environ, {"QUICKNODE_API_KEY": ""}),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                return_value=datetime(2026, 4, 26, tzinfo=UTC),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_get_hyperliquid_interval_supports_4h(self):
        self.assertEqual(get_hyperliquid_interval("4h"), "4h")
        self.assertEqual(get_hyperliquid_frequency("4h"), 240)

    def test_hyperliquid_candles_normalizes_base_volume_as_notional(self):
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 25, 1, tzinfo=UTC)
        data = [
            {
                "t": int(timestamp_from.timestamp() * 1000),
                "o": "1",
                "h": "2",
                "l": "0.5",
                "c": "1.5",
                "v": "10",
                "n": 3,
            }
        ]

        with patch(
            "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
            side_effect=[data, []],
        ):
            df = hyperliquid_candles("BTC", timestamp_from, timestamp_to)

        self.assertEqual(list(df.index), [pd.Timestamp(timestamp_from)])
        self.assertEqual(df.iloc[0].open, Decimal(1))
        self.assertEqual(df.iloc[0].notional, Decimal(10))
        self.assertEqual(df.iloc[0].trades, 3)

    def test_quicknode_fills_only_missing_completed_candles(self):
        start = pd.Timestamp("2026-04-25", tz="UTC")
        end = start + timedelta(minutes=3)
        native = pd.DataFrame(
            {"notional": [Decimal(1)]}, index=[start + timedelta(minutes=1)]
        )
        vendor = pd.DataFrame(
            {"notional": [Decimal(2)] * 4},
            index=pd.date_range(start, periods=4, freq="min"),
        )
        for coin, seconds in (("BTC", 0), ("@142", 0), ("BTC", -2), ("BTC", 2)):
            shifted = native.copy()
            shifted.index = shifted.index + timedelta(seconds=seconds)
            with self.subTest(coin=coin, seconds=seconds):
                with (
                    patch.dict(os.environ, {"QUICKNODE_API_KEY": "test-key"}),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.native_hyperliquid_candles",
                        return_value=shifted,
                    ) as native_request,
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.history_start",
                        return_value=start,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.quicknode_candles",
                        return_value=vendor,
                    ) as request,
                ):
                    frame = hyperliquid_candles(coin, start, end)
                native_request.assert_called_once_with(coin, start, end, "1m")
                self.assertTrue(all(c.args[0] == coin for c in request.call_args_list))
                self.assertEqual(request.call_count, 2 if seconds == 0 else 1)
                if seconds == 0:
                    expected_index = list(pd.date_range(start, periods=3, freq="min"))
                    expected_quantity = [Decimal(2), Decimal(1), Decimal(2)]
                elif seconds < 0:
                    expected_index = [shifted.index[0], start + timedelta(minutes=2)]
                    expected_quantity = [Decimal(1), Decimal(2)]
                else:
                    expected_index = [start, shifted.index[0]]
                    expected_quantity = [Decimal(2), Decimal(1)]
                self.assertEqual(frame.index.tolist(), expected_index)
                self.assertEqual(frame.notional.tolist(), expected_quantity)
                self.assertEqual(frame.columns.tolist(), ["notional"])

    def test_missing_key_or_disabled_fallback_never_requests_vendor_data(self):
        start = pd.Timestamp("2026-04-25", tz="UTC")
        for key, coin, allow in (
            ("", "BTC", True),
            ("test-key", "BTC", False),
            ("", "@142", True),
            ("test-key", "@142", False),
        ):
            with (
                self.subTest(coin=coin, allow=allow),
                patch.dict(os.environ, {"QUICKNODE_API_KEY": key}),
                patch(
                    "quant_tick.exchanges.hyperliquid.candles.native_hyperliquid_candles",
                    return_value=pd.DataFrame([]),
                ),
                patch(
                    "quant_tick.exchanges.hyperliquid.candles.quicknode_candles"
                ) as request,
            ):
                self.assertTrue(
                    hyperliquid_candles(
                        coin, start, start + timedelta(minutes=1), allow_quicknode=allow
                    ).empty
                )
            request.assert_not_called()

    def test_native_error_is_not_interpreted_as_paid_history_gap(self):
        start = pd.Timestamp("2026-04-25", tz="UTC")
        with (
            patch.dict(os.environ, {"QUICKNODE_API_KEY": "test-key"}),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.native_hyperliquid_candles",
                side_effect=TimeoutError,
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.quicknode_candles"
            ) as request,
            self.assertRaises(TimeoutError),
        ):
            hyperliquid_candles("BTC", start, start + timedelta(minutes=1))
        request.assert_not_called()

    def test_exchange_candles_api_dispatches_hyperliquid(self):
        symbol = SimpleNamespace(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="",
            clamp_timestamp_range=lambda ts_from, ts_to: (ts_from, ts_to),
        )
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 26, tzinfo=UTC)
        expected = pd.DataFrame([])

        with patch(
            "quant_tick.exchanges.api.hyperliquid_candles",
            return_value=expected,
        ) as mocked:
            result = exchange_candles_api(
                symbol,
                timestamp_from,
                timestamp_to,
                resolution="4h",
            )

        mocked.assert_called_once_with(
            "BTC",
            timestamp_from=timestamp_from,
            timestamp_to=timestamp_to,
            resolution="4h",
        )
        self.assertTrue(result.equals(expected))

    def test_exchange_candles_api_uses_symbol_resolution(self):
        symbol = SimpleNamespace(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="4h",
            clamp_timestamp_range=lambda ts_from, ts_to: (ts_from, ts_to),
        )
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 26, tzinfo=UTC)
        expected = pd.DataFrame([])

        with patch(
            "quant_tick.exchanges.api.hyperliquid_candles",
            return_value=expected,
        ) as mocked:
            result = exchange_candles_api(symbol, timestamp_from, timestamp_to)

        mocked.assert_called_once_with(
            "BTC",
            timestamp_from=timestamp_from,
            timestamp_to=timestamp_to,
            resolution="4h",
        )
        self.assertTrue(result.equals(expected))

    def test_exchange_candles_api_requires_resolution(self):
        symbol = SimpleNamespace(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="",
            clamp_timestamp_range=lambda ts_from, ts_to: (ts_from, ts_to),
        )
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 26, tzinfo=UTC)

        with self.assertRaises(ValueError):
            exchange_candles_api(symbol, timestamp_from, timestamp_to)


class ExchangeCandleFetchTest(BaseSymbolTest, TestCase):
    def history_market(self, start):
        market = SimpleNamespace(
            now=start + pd.Timedelta("6h"), bars=[], closes={}, fills=[], fallback=True
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name in ("hyperliquid", "quicknode"):
            stack.enter_context(
                patch(
                    f"quant_tick.exchanges.{name}.candles.get_current_time",
                    side_effect=lambda: market.now,
                )
            )
        stack.enter_context(
            patch(
                "quant_tick.exchanges.hyperliquid.candles.available",
                side_effect=lambda: market.fallback,
            )
        )
        stack.enter_context(
            patch(
                "quant_tick.exchanges.hyperliquid.candles.history_start",
                return_value=start - pd.Timedelta("1d"),
            )
        )

        def native(coin, period, lower, upper):
            step = pd.Timedelta(minutes=get_hyperliquid_frequency(period))
            return [
                {
                    "t": at.value // 1_000_000,
                    "T": market.closes.get(at, at + step).value // 1_000_000 - 1,
                    "s": coin,
                    "i": period,
                    "o": str(price),
                    "h": str(price),
                    "l": str(price),
                    "c": str(price),
                    "v": "1",
                    "n": 1,
                }
                for at, price in market.bars
                if at <= market.now
                and at.value // 1_000_000 < upper
                and market.closes.get(at, at + step).value // 1_000_000 > lower
            ]

        def fills(coin, lower, upper):
            return (
                {"timestamp": at, "price": Decimal(price), "size": Decimal(1)}
                for at, price in market.fills
                if lower <= at < upper and at <= market.now
            )

        market.native = stack.enter_context(
            patch(
                "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                side_effect=native,
            )
        )
        market.paid = stack.enter_context(
            patch(
                "quant_tick.exchanges.quicknode.candles.iter_trades",
                side_effect=fills,
            )
        )
        return market

    def read_history(self, symbol, start, end, *, retry=False, resolution=60):
        exchange_candles(symbol, start, end, retry=retry, resolution=resolution)
        return [
            (row.timestamp, row.close, row.json_data["trades"])
            for row in ExchangeCandleData.objects.filter(symbol=symbol).order_by(
                "timestamp"
            )
        ]

    def test_corrected_native_open_replaces_the_old_open_on_full_retry(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour, second = pd.Timedelta("1h"), pd.Timedelta("1s")
        market = self.history_market(start)
        saved, fresh = self.get_hyperliquid_symbol(), self.get_hyperliquid_symbol()
        opening = start + hour - 2 * second
        market.bars = [(opening, 111)]
        market.fills = [(start + hour / 2, 88), (start + 1.5 * hour, 111)]
        self.assertEqual(
            self.read_history(saved, start, start + 2 * hour, retry=True),
            [(opening, 111, 1)],
        )
        market.bars = [(start + hour, 111)]
        actual = self.read_history(saved, start, start + 2 * hour, retry=True)
        expected = self.read_history(fresh, start, start + 2 * hour, retry=True)
        self.assertEqual(expected, [(start, 88, 1), (start + hour, 111, 1)])
        self.assertEqual(actual, expected)

    def test_completed_native_replaces_a_provisional_fallback_on_append(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour, second = pd.Timedelta("1h"), pd.Timedelta("1s")
        market = self.history_market(start)
        symbol = self.get_hyperliquid_symbol()
        market.bars = [(start + 2 * second, 111)]
        market.fills = [(start + second, 99)]
        market.now = start + hour
        self.assertEqual(self.read_history(symbol, start, market.now), [(start, 99, 1)])
        market.now += pd.Timedelta("1min")
        self.assertEqual(
            self.read_history(symbol, start + hour, market.now),
            [(start + 2 * second, 111, 1)],
        )
        self.assertNotIn(
            "_native_pending_until",
            ExchangeCandleData.objects.get(symbol=symbol).to_row(),
        )
        market.native.reset_mock()
        market.paid.reset_mock()
        self.read_history(symbol, start + hour, market.now)
        market.native.assert_not_called()
        market.paid.assert_not_called()

    def test_vanished_provisional_native_retires_its_refresh_deadline(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        market = self.history_market(start)
        end = start + pd.Timedelta("1min2s")
        for expired in (False, True):
            with self.subTest(expired=expired):
                symbol = self.get_hyperliquid_symbol()
                market.bars = [(start + pd.Timedelta("2s"), 111)]
                market.fills = [(start + pd.Timedelta("1s"), 99)]
                market.now = start + pd.Timedelta("1min")
                self.read_history(symbol, start, market.now, resolution=1)
                market.bars = []
                market.fills = []
                market.now = end + (pd.Timedelta("10d") if expired else pd.Timedelta(0))
                self.assertEqual(
                    self.read_history(symbol, start, end, resolution=1),
                    [(start, 99, 1)],
                )
                self.assertNotIn(
                    "_native_pending_until",
                    ExchangeCandleData.objects.get(symbol=symbol).json_data,
                )
                market.native.reset_mock()
                market.paid.reset_mock()
                self.read_history(symbol, start, end, resolution=1)
                market.native.assert_not_called()
                market.paid.assert_not_called()

    def test_native_close_corrections_replace_rows_and_bound_ordinary_collection(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour, second = pd.Timedelta("1h"), pd.Timedelta("1s")
        market = self.history_market(start)
        for opening_shift, closing_shift in ((0, -2), (2, 0)):
            with self.subTest(opening=opening_shift, closing=closing_shift):
                symbol = self.get_hyperliquid_symbol()
                market.bars = [(start - hour, 101)]
                market.closes = {}
                self.read_history(symbol, start - hour, start)
                opening = start + opening_shift * second
                closing = start + hour + closing_shift * second
                market.bars = [(opening, 111)]
                market.closes = {opening: closing}
                expected = [(start - hour, 101, 1), (opening, 111, 1)]
                self.assertEqual(self.read_history(symbol, start, closing), expected)
                self.assertEqual(
                    ExchangeCandleData.objects.get(
                        symbol=symbol, timestamp=opening
                    ).coverage_end(),
                    closing,
                )
                market.native.reset_mock()
                market.paid.reset_mock()
                self.assertEqual(self.read_history(symbol, start, closing), expected)
                market.native.assert_not_called()
                market.paid.assert_not_called()
                market.bars.append((start + hour, 121))
                expected.append((start + hour, 121, 1))
                self.assertEqual(
                    self.read_history(symbol, start, start + 2 * hour), expected
                )
                market.native.reset_mock()
                market.paid.reset_mock()
                self.assertEqual(
                    self.read_history(symbol, start, start + 2 * hour), expected
                )
                market.native.assert_not_called()
                market.paid.assert_not_called()

        symbol = self.get_hyperliquid_symbol()
        market.bars = [(start, 101)]
        market.closes = {start: start + hour + 2 * second}
        self.read_history(symbol, start, start + 2 * hour, retry=True)
        market.bars = [(start, 121)]
        market.closes = {start: start + hour}
        self.assertEqual(
            self.read_history(symbol, start, start + hour, retry=True),
            [(start, 121, 1)],
        )

    def test_empty_retry_uses_retained_native_close_as_an_instant(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        minute = pd.Timedelta("1min")
        closing = start + minute + pd.Timedelta("2s")
        market = self.history_market(start)
        market.fallback = False
        for milliseconds in (-500, 0, 500, 1000):
            with self.subTest(milliseconds=milliseconds):
                symbol = self.get_hyperliquid_symbol()
                market.bars = [(start, 111)]
                market.closes = {start: closing}
                expected = [(start, 111, 1)]
                self.assertEqual(
                    self.read_history(symbol, start, closing, retry=True, resolution=1),
                    expected,
                )
                self.read_history(
                    symbol, start + minute, start + 2 * minute, retry=True, resolution=1
                )
                market.bars = []
                self.assertEqual(
                    self.read_history(
                        symbol,
                        start,
                        closing + pd.Timedelta(milliseconds=milliseconds),
                        retry=True,
                        resolution=1,
                    ),
                    expected if milliseconds < 0 else [],
                )

    def test_completed_native_hours_do_not_create_a_gap_at_an_early_close(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour = pd.Timedelta("1h")
        market = self.history_market(start)
        for seconds in (29, 31):
            with self.subTest(seconds=seconds):
                symbol = self.get_hyperliquid_symbol()
                market.now = start + 6 * hour
                market.bars = [(start, 101), (start + hour, 111)]
                market.closes = {start: start + hour - pd.Timedelta(seconds=seconds)}
                market.fills = [(start + hour / 2, 101), (start + 1.5 * hour, 111)]
                expected = self.read_history(symbol, start, start + 2 * hour)
                self.assertEqual(expected, [(start, 101, 1), (start + hour, 111, 1)])
                for expired in (False, True):
                    if expired:
                        market.now = start + 5020 * hour
                        market.bars = []
                    market.native.reset_mock()
                    market.paid.reset_mock()
                    for _ in range(2):
                        self.assertEqual(
                            self.read_history(symbol, start, start + 2 * hour), expected
                        )
                    market.native.assert_not_called()
                    market.paid.assert_not_called()

    def test_native_reported_close_removes_an_adjacent_fallback(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour, second = pd.Timedelta("1h"), pd.Timedelta("1s")
        market = self.history_market(start)
        for native_first in (False, True):
            with self.subTest(native_first=native_first):
                symbol = self.get_hyperliquid_symbol()
                market.bars = [(start, 111)] if native_first else []
                market.closes = {start: start + hour + 2 * second}
                market.fills = [(start + hour + second, 99)]
                if native_first:
                    self.read_history(symbol, start, start + 2 * hour, retry=True)
                self.read_history(symbol, start + hour, start + 2 * hour, retry=True)
                market.bars = [(start, 111)]
                self.assertEqual(
                    self.read_history(
                        symbol, start, start + hour + 2 * second, retry=True
                    ),
                    [(start, 111, 1)],
                )

    def test_reported_native_close_controls_fallback_and_storage_completion(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour, second = pd.Timedelta("1h"), pd.Timedelta("1s")
        market = self.history_market(start)
        market.now = start + hour
        for shift, expected in ((2, 111), (-2, 99)):
            with self.subTest(opening_shift=shift):
                symbol = self.get_hyperliquid_symbol()
                opening = start + shift * second
                market.bars = [(opening, 111)]
                market.closes = {opening: start + hour - shift * second}
                market.fills = [(start + 30 * second, 99)]
                self.assertEqual(
                    self.read_history(symbol, start, market.now, retry=True),
                    [(opening if shift > 0 else start, expected, 1)],
                )

    def test_monthly_pagination_uses_the_reported_calendar_close(self):
        start = pd.Timestamp("2026-01-01T00:00Z")
        end = pd.Timestamp("2026-03-01T00:00Z")
        market = self.history_market(start)
        market.now = end
        rows = [
            {
                "t": at.value // 1_000_000,
                "T": (at + pd.DateOffset(months=1)).value // 1_000_000 - 1,
                "o": "100",
                "h": "100",
                "l": "100",
                "c": "100",
                "v": "1",
                "n": 1,
            }
            for at in pd.date_range(start, periods=2, freq="MS")
        ]
        market.native.side_effect = lambda coin, interval, lower, upper: [
            row for row in rows if row["T"] >= lower and row["t"] < upper
        ]
        frame = hyperliquid_candles("BTC", start, end, "1M")
        self.assertEqual(
            list(frame.index), list(pd.date_range(start, periods=2, freq="MS"))
        )
        market.native.assert_called_once()
        market.paid.assert_not_called()

    def test_native_predecessor_bounds_a_narrow_fallback_read(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour = pd.Timedelta("1h")
        market = self.history_market(start)
        narrow, wide = self.get_hyperliquid_symbol(), self.get_hyperliquid_symbol()
        market.bars = [(start + hour - pd.Timedelta("2s"), 111)]
        market.fills = [(start + 1.5 * hour, 111)]
        self.assertEqual(
            self.read_history(narrow, start + hour, start + 2 * hour, retry=True), []
        )
        market.paid.assert_not_called()
        expected = self.read_history(wide, start, start + 2 * hour, retry=True)
        self.assertEqual([row for row in expected if row[0] >= start + hour], [])

        market.bars = []
        self.read_history(narrow, start + hour, start + 2 * hour)
        self.assertEqual(ExchangeCandleData.objects.filter(symbol=narrow).count(), 1)
        market.bars = [(start + hour - pd.Timedelta("2s"), 111)]
        # The predecessor is outside the write range but supersedes the saved fallback.
        self.read_history(narrow, start + hour, start + 3 * hour)
        self.assertFalse(ExchangeCandleData.objects.filter(symbol=narrow).exists())

    def test_inspected_native_overlap_does_not_repeat_paid_reads(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour, second = pd.Timedelta("1h"), pd.Timedelta("1s")
        market = self.history_market(start)
        split, wide = self.get_hyperliquid_symbol(), self.get_hyperliquid_symbol()
        market.bars = [(start + 2 * second, 111)]
        market.fills = [(start + hour + second, 111)]
        self.read_history(split, start, start + hour + 2 * second)
        self.read_history(split, start + hour, start + 2 * hour)
        self.read_history(wide, start, start + 2 * hour)
        market.native.reset_mock()
        market.paid.reset_mock()
        for _ in range(2):
            self.assertEqual(
                self.read_history(split, start + hour, start + 2 * hour),
                self.read_history(wide, start + hour, start + 2 * hour),
            )
        market.native.assert_not_called()
        market.paid.assert_not_called()

    def test_retained_native_close_bounds_fallback_and_retains_fetch_marker(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        minute, second = pd.Timedelta("1min"), pd.Timedelta("1s")
        market = self.history_market(start)
        for shift in (-1, 0, 1):
            with self.subTest(opening_shift=shift):
                symbol = self.get_hyperliquid_symbol()
                opening = start + shift * second
                closing = start + minute + 2 * second
                market.now = start + pd.Timedelta("6h")
                market.bars = [(opening, 111)]
                market.closes = {opening: closing}
                market.fills = [(start + minute + second, 111)]
                expected = [(opening, 111, 1)]
                self.assertEqual(
                    self.read_history(
                        symbol, start - minute, closing, retry=True, resolution=1
                    ),
                    expected,
                )
                market.now += pd.Timedelta("10d")
                market.bars = []
                self.assertEqual(
                    self.read_history(
                        symbol,
                        start + minute,
                        start + 2 * minute,
                        retry=True,
                        resolution=1,
                    ),
                    expected,
                )
                market.native.reset_mock()
                market.paid.reset_mock()
                for _ in range(2):
                    self.assertEqual(
                        self.read_history(
                            symbol, start + minute, start + 2 * minute, resolution=1
                        ),
                        expected,
                    )
                market.native.assert_not_called()
                market.paid.assert_not_called()

    def test_future_requests_only_save_and_mark_completed_history(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        hour = pd.Timedelta("1h")
        market = self.history_market(start)
        market.bars = [(start + i * hour, 91 + i) for i in range(3)]
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                market.fallback = fallback
                symbol = self.get_hyperliquid_symbol()
                market.now = start + 1.5 * hour
                self.assertEqual(
                    self.read_history(symbol, start, start + 3 * hour), [(start, 91, 1)]
                )
                marker = ExchangeCandleData.objects.get(symbol=symbol).json_data[
                    "_fetched_until"
                ]
                self.assertLessEqual(pd.Timestamp(marker), market.now)
                market.now = start + 2 * hour
                self.read_history(symbol, start, start + 4 * hour)
                market.native.reset_mock()
                market.paid.reset_mock()
                self.read_history(symbol, start, start + 4 * hour)
                market.native.assert_not_called()
                market.paid.assert_not_called()
                market.now = start + 3 * hour
                self.assertEqual(
                    self.read_history(symbol, start, market.now),
                    [(start + i * hour, 91 + i, 1) for i in range(3)],
                )

    def test_sparse_fallback_refresh_loads_only_its_neighbors(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        minute = pd.Timedelta("1min")
        market = self.history_market(start)
        symbol = self.get_hyperliquid_symbol()
        market.now = start + 540 * minute
        market.bars = [(start + i * minute, 100) for i in range(0, 513, 2)]
        market.fills = [
            (start + i * minute + pd.Timedelta("1s"), 101) for i in (3, 509)
        ]
        expected = self.read_history(
            symbol, start, start + 513 * minute, retry=True, resolution=1
        )
        self.assertEqual(len(expected), 259)
        market.now += pd.Timedelta("10d")
        loaded = []
        from_db = ExchangeCandleData.from_db

        def capture(cls, *args, **kwargs):
            row = from_db(*args, **kwargs)
            loaded.append(row.timestamp)
            return row

        with patch.object(ExchangeCandleData, "from_db", classmethod(capture)):
            exchange_candles(symbol, start, start + 513 * minute, resolution=1)
        near = {start + i * minute for i in (2, 3, 4, 508, 509, 510)}
        self.assertTrue(set(loaded) <= near)
        self.assertLessEqual(len(loaded), len(near))
        self.assertEqual(
            [
                (row.timestamp, row.close, row.json_data["trades"])
                for row in ExchangeCandleData.objects.filter(symbol=symbol)
            ],
            expected,
        )

    def test_overlapping_retries_keep_the_native_candle_in_either_order(self):
        start = pd.Timestamp("2026-04-25T00:00Z")
        hour = pd.Timedelta("1h")
        opening = start + pd.Timedelta("2s")
        native = {
            "t": opening.value // 1_000_000,
            "o": "1",
            "h": "2",
            "l": "0.5",
            "c": "1.5",
            "v": "10",
            "n": 1,
        }
        fallback = self.get_candle_data(start + hour).assign(volume=15, trades=1)
        fallback = fallback.set_index("timestamp")
        for native_first in (False, True):
            for untagged in (False, True):
                with self.subTest(native_first=native_first, untagged=untagged):
                    symbol = self.get_hyperliquid_symbol()
                    windows = [
                        (start, opening + hour),
                        (start + hour, start + 2 * hour),
                    ]
                    if not native_first:
                        windows.reverse()
                    with (
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                            return_value=start + 3 * hour,
                        ),
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.available",
                            return_value=True,
                        ),
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.history_start",
                            return_value=start,
                        ),
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                            side_effect=lambda coin, interval, lower, upper: (
                                [native]
                                if native["t"] + 3_600_000 > lower
                                and native["t"] <= upper
                                else []
                            ),
                        ),
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.quicknode_candles",
                            side_effect=lambda coin, lower, upper, **kw: fallback.loc[
                                (fallback.index >= lower) & (fallback.index < upper)
                            ],
                        ),
                    ):
                        for lower, upper in windows:
                            exchange_candles(
                                symbol, lower, upper, resolution=60, retry=True
                            )
                            if untagged:
                                for row in ExchangeCandleData.objects.filter(
                                    symbol=symbol
                                ):
                                    row.json_data.pop("_candle_source", None)
                                    row.save(update_fields=["json_data"])
                    saved = ExchangeCandleData.objects.get(symbol=symbol)
                    self.assertEqual(saved.timestamp, opening)
                    self.assertEqual(saved.notional, 10)
                    self.assertEqual(saved.json_data["trades"], 1)
                    self.assertNotIn("_candle_source", saved.to_row())
                    symbol.delete()

    def test_unfinished_native_bar_does_not_remove_completed_fallback(self):
        start = pd.Timestamp("2026-04-25T00:00Z")
        hour = pd.Timedelta("1h")
        fallback = self.get_candle_data(start).assign(volume=15, trades=1)
        fallback = fallback.set_index("timestamp")
        symbol = self.get_hyperliquid_symbol()
        with (
            patch(
                "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                return_value=start + 2 * hour,
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.available", return_value=True
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.history_start",
                return_value=start,
            ),
            patch(
                "quant_tick.exchanges.hyperliquid.candles.quicknode_candles",
                return_value=fallback,
            ) as paid,
            patch(
                "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                side_effect=[
                    [],
                    [
                        {
                            "t": (start + pd.Timedelta("2s")).value // 1_000_000,
                            "o": "1",
                            "h": "2",
                            "l": "0.5",
                            "c": "1.5",
                            "v": "10",
                            "n": 1,
                        }
                    ],
                ],
            ),
        ):
            for _ in range(2):
                exchange_candles(symbol, start, start + hour, resolution=60, retry=True)
        self.assertEqual(paid.call_count, 2)
        saved = ExchangeCandleData.objects.get(symbol=symbol)
        self.assertEqual(saved.timestamp, start)
        self.assertEqual(saved.notional, 10)
        self.assertEqual(saved.json_data["trades"], 1)

    def test_hyperliquid_fallback_and_retry_preserve_offset_request_instants(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        end = start + pd.Timedelta("4h")
        for zone in ("UTC", "America/New_York", "Asia/Tokyo"):
            with self.subTest(zone=zone):
                symbol = self.get_hyperliquid_symbol()
                frame = self.get_candle_data(start).set_index("timestamp")
                ExchangeCandleData.write(symbol, 240, start, end, frame)
                lower, upper = start.tz_convert(zone), end.tz_convert(zone)
                with (
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                        return_value=upper,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                        return_value=[],
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.available",
                        return_value=True,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.history_start",
                        return_value=lower,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.quicknode_candles",
                        return_value=frame.copy(),
                    ) as fallback,
                ):
                    result = hyperliquid_candles("BTC", lower, upper, resolution=240)
                    self.assertEqual(list(result.index), [start])
                    fallback.assert_called_once_with("BTC", start, end, resolution=240)
                    fallback.reset_mock()
                    exchange_candles(symbol, lower, upper, resolution=240, retry=True)
                    fallback.assert_called_once_with("BTC", start, end, resolution=240)
                saved = ExchangeCandleData.objects.get(symbol=symbol)
                self.assertEqual(saved.timestamp, start)
                self.assertEqual(saved.close, Decimal("1.5"))

    def test_native_collection_includes_the_repeated_daylight_saving_hour(self):
        zone = ZoneInfo("America/New_York")
        lower = datetime(2026, 11, 1, 1, tzinfo=zone, fold=0)
        upper = datetime(2026, 11, 1, 1, tzinfo=zone, fold=1)
        start = pd.Timestamp("2026-11-01T05:00Z")
        end = start + pd.Timedelta("1h")
        for retry in (False, True):
            with self.subTest(retry=retry):
                symbol = self.get_symbol(exchange=Exchange.COINBASE)
                with patch(
                    "quant_tick.exchanges.api.coinbase_candles",
                    return_value=self.get_candle_data(start),
                ) as request:
                    exchange_candles(symbol, lower, upper, resolution=60, retry=retry)
                request.assert_called_once_with(
                    symbol.api_symbol,
                    timestamp_from=start,
                    timestamp_to=end,
                    resolution=60,
                )
                self.assertEqual(
                    ExchangeCandleData.objects.get(symbol=symbol).timestamp, start
                )

    def test_retry_preserves_candles_aging_out_during_native_request(self):
        before = pd.Timestamp("2026-12-03T12:00:59Z")
        after = before + pd.Timedelta("1s")
        cutoff = before.floor("min") - pd.Timedelta(minutes=4999)
        end = cutoff + pd.Timedelta("3min")
        for returned_edge in (False, True):
            with self.subTest(returned_edge=returned_edge):
                symbol = self.get_hyperliquid_symbol()
                original = self.get_candle_data(
                    *pd.date_range(cutoff, end, freq="min", inclusive="left")
                )
                ExchangeCandleData.write(symbol, 1, cutoff, end, original)
                clock = [before]

                def response(*args, clock=clock, returned_edge=returned_edge):
                    clock[0] = after
                    timestamps = [cutoff + pd.Timedelta("2min")]
                    if returned_edge:
                        timestamps.insert(0, cutoff)
                    return [
                        {
                            "t": int(ts.timestamp() * 1000),
                            "o": "7",
                            "h": "7",
                            "l": "7",
                            "c": "7",
                            "v": "10",
                            "n": 1,
                        }
                        for ts in timestamps
                    ]

                with (
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.available",
                        return_value=False,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                        side_effect=lambda clock=clock: clock[0],
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response",
                        side_effect=response,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.quicknode_candles"
                    ) as paid,
                ):
                    exchange_candles(symbol, cutoff, end, resolution="1m", retry=True)
                paid.assert_not_called()
                rows = list(ExchangeCandleData.objects.filter(symbol=symbol))
                self.assertEqual(
                    [row.timestamp for row in rows],
                    [cutoff, cutoff + pd.Timedelta("2min")],
                )
                self.assertEqual(
                    rows[0].close, Decimal(7) if returned_edge else Decimal("1.5")
                )
                self.assertEqual(rows[-1].close, Decimal(7))

    @patch.dict(os.environ, {"QUICKNODE_API_KEY": ""})
    def test_retry_preserves_history_before_provider_coverage(self):
        now = pd.Timestamp("2026-12-02T12:00:00Z")
        cutoff = now - pd.Timedelta(hours=4999)
        start, end = cutoff - pd.Timedelta(hours=2), cutoff + pd.Timedelta(hours=2)

        def retry(symbol, until):
            call_command(
                "exchange_candles",
                "--code-name",
                symbol.code_name,
                "--date-from",
                start.strftime("%Y-%m-%d"),
                "--time-from",
                start.strftime("%H:%M"),
                "--date-to",
                until.strftime("%Y-%m-%d"),
                "--time-to",
                until.strftime("%H:%M"),
                "--retry",
            )

        for vendor in (False, True):
            with self.subTest(quicknode=vendor):
                symbol = self.get_hyperliquid_symbol()
                original = self.get_candle_data(
                    *pd.date_range(start, end, freq="h", inclusive="left")
                )
                ExchangeCandleData.write(symbol, 60, start, end, original)
                with (
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.get_current_time",
                        return_value=now,
                    ),
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.get_hyperliquid_candle_response"
                    ) as native,
                    patch(
                        "quant_tick.exchanges.hyperliquid.candles.quicknode_candles"
                    ) as paid,
                ):
                    retry(symbol, cutoff - pd.Timedelta(hours=1))
                    native.assert_not_called()
                    paid.assert_not_called()
                    self.assertEqual(
                        ExchangeCandleData.objects.filter(symbol=symbol).count(), 4
                    )
                    native.return_value = [
                        {
                            "t": int(
                                (cutoff + pd.Timedelta(hours=1)).timestamp() * 1000
                            ),
                            "o": "7",
                            "h": "7",
                            "l": "7",
                            "c": "7",
                            "v": "10",
                            "n": 1,
                        }
                    ]
                    paid.return_value = self.get_candle_data(cutoff).set_index(
                        "timestamp"
                    )
                    with (
                        patch.dict(
                            os.environ, {"QUICKNODE_API_KEY": "test" if vendor else ""}
                        ),
                        patch(
                            "quant_tick.exchanges.hyperliquid.candles.history_start",
                            return_value=cutoff - pd.Timedelta(hours=1),
                        ),
                    ):
                        retry(symbol, end)
                    if vendor:
                        paid.assert_called_once()
                    else:
                        paid.assert_not_called()
                rows = list(ExchangeCandleData.objects.filter(symbol=symbol))
                expected = [start, start + pd.Timedelta(hours=1)]
                if vendor:
                    expected.append(cutoff)
                expected.append(cutoff + pd.Timedelta(hours=1))
                self.assertEqual([row.timestamp for row in rows], expected)
                self.assertEqual(rows[0].close, Decimal("1.5"))
                self.assertEqual(rows[-1].close, Decimal(7))

    def test_paid_retry_cannot_delete_expired_native_candles(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        minute = pd.Timedelta("1min")
        market = self.history_market(start)
        for neighboring_fill in (False, True):
            with self.subTest(neighboring_fill=neighboring_fill):
                symbol = self.get_hyperliquid_symbol()
                market.now = start + 3 * minute
                market.bars = [(start, 101), (start + minute, 102)]
                market.fills = [(start + 2 * minute + pd.Timedelta("1s"), 105)]
                self.read_history(symbol, start, market.now, retry=True, resolution=1)
                fallback = ExchangeCandleData.objects.get(
                    symbol=symbol, timestamp=start + 2 * minute
                )
                # Older paid candles have quote turnover but no source tag.
                fallback.json_data.pop("_candle_source")
                fallback.save(update_fields=["json_data"])
                market.now += pd.Timedelta("10d")
                market.bars = []
                market.fills = []
                if neighboring_fill:
                    market.fills = [(start + 2 * minute + pd.Timedelta("1s"), 123)]
                expected = [(start, 101, 1), (start + minute, 102, 1)]
                if neighboring_fill:
                    expected.append((start + 2 * minute, 123, 1))
                self.assertEqual(
                    self.read_history(
                        symbol, start, start + 3 * minute, retry=True, resolution=1
                    ),
                    expected,
                )

    def test_current_native_bar_counts_towards_the_retention_limit(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        minute, second = pd.Timedelta("1min"), pd.Timedelta("1s")
        market = self.history_market(start)
        for current in (4999, 5000, 5001):
            for paid in (False, True):
                with self.subTest(current=current, paid=paid):
                    symbol = self.get_hyperliquid_symbol()
                    market.now = start + 2 * minute
                    market.bars = [(start, 101), (start + minute, 102)]
                    market.fills = []
                    self.read_history(
                        symbol, start, market.now, retry=True, resolution=1
                    )
                    market.now = start + current * minute + 30 * second
                    market.bars = [
                        (start + i * minute, 101 + i)
                        for i in range(current - 4999, current + 1)
                    ]
                    market.fills = [(start + second, 88)] if paid else []
                    self.assertEqual(
                        self.read_history(
                            symbol, start, start + 2 * minute, retry=True, resolution=1
                        ),
                        [(start, 101, 1), (start + minute, 102, 1)],
                    )

    def get_candle_data(self, *timestamps: datetime) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "timestamp": timestamp,
                    "open": Decimal(1),
                    "high": Decimal(2),
                    "low": Decimal("0.5"),
                    "close": Decimal("1.5"),
                    "notional": Decimal(10),
                }
                for timestamp in timestamps
            ]
        )

    def get_hyperliquid_symbol(self):
        return self.get_symbol(
            exchange=Exchange.HYPERLIQUID,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="1h",
        )

    def test_exchange_candles_skips_covered_range_without_retry(self):
        symbol = self.get_hyperliquid_symbol()
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 25, 2, tzinfo=UTC)
        data = self.get_candle_data(
            timestamp_from,
            timestamp_from + pd.Timedelta("1h"),
        )
        ExchangeCandleData.write(symbol, 60, timestamp_from, timestamp_to, data)

        with patch("quant_tick.exchanges.api.exchange_candles_api") as mocked:
            exchange_candles(symbol, timestamp_from, timestamp_to)

        mocked.assert_not_called()

    def test_exchange_candles_fetches_missing_tail_without_retry(self):
        symbol = self.get_hyperliquid_symbol()
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 25, 3, 30, tzinfo=UTC)
        ExchangeCandleData.write(
            symbol,
            60,
            timestamp_from,
            timestamp_from + pd.Timedelta("1h"),
            self.get_candle_data(timestamp_from),
        )
        fetched = self.get_candle_data(
            timestamp_from + pd.Timedelta("1h"),
            timestamp_from + pd.Timedelta("2h30min"),
        )

        with patch(
            "quant_tick.exchanges.api.exchange_candles_api",
            return_value=fetched,
        ) as mocked:
            exchange_candles(symbol, timestamp_from, timestamp_to)

        mocked.assert_called_once_with(
            symbol,
            timestamp_from,
            timestamp_to,
            resolution="1h",
        )
        timestamps = list(
            ExchangeCandleData.objects.filter(symbol=symbol).values_list(
                "timestamp",
                flat=True,
            )
        )
        self.assertEqual(
            timestamps,
            [
                timestamp_from,
                timestamp_from + pd.Timedelta("1h"),
                timestamp_from + pd.Timedelta("2h30min"),
            ],
        )

    def test_exchange_candles_fetches_missing_middle_window_without_retry(self):
        symbol = self.get_hyperliquid_symbol()
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 25, 4, tzinfo=UTC)
        ExchangeCandleData.write(
            symbol,
            60,
            timestamp_from,
            timestamp_to,
            self.get_candle_data(
                timestamp_from,
                timestamp_from + pd.Timedelta("3h"),
            ),
        )
        fetched = self.get_candle_data(
            timestamp_from + pd.Timedelta("1h"),
            timestamp_from + pd.Timedelta("2h"),
            timestamp_from + pd.Timedelta("3h"),
        )

        with patch(
            "quant_tick.exchanges.api.exchange_candles_api",
            return_value=fetched,
        ) as mocked:
            exchange_candles(symbol, timestamp_from, timestamp_to)

        mocked.assert_called_once_with(
            symbol,
            timestamp_from,
            timestamp_to,
            resolution="1h",
        )
        timestamps = list(
            ExchangeCandleData.objects.filter(symbol=symbol).values_list(
                "timestamp",
                flat=True,
            )
        )
        self.assertEqual(
            timestamps,
            [
                timestamp_from,
                timestamp_from + pd.Timedelta("1h"),
                timestamp_from + pd.Timedelta("2h"),
                timestamp_from + pd.Timedelta("3h"),
            ],
        )

    def test_exchange_candles_retry_replaces_full_range(self):
        symbol = self.get_hyperliquid_symbol()
        timestamp_from = datetime(2026, 4, 25, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 25, 2, tzinfo=UTC)
        ExchangeCandleData.write(
            symbol,
            60,
            timestamp_from,
            timestamp_to,
            self.get_candle_data(
                timestamp_from,
                timestamp_from + pd.Timedelta("1h"),
            ),
        )
        fetched = self.get_candle_data(timestamp_from + pd.Timedelta("1h"))

        with patch(
            "quant_tick.exchanges.api.exchange_candles_api",
            return_value=fetched,
        ) as mocked:
            exchange_candles(symbol, timestamp_from, timestamp_to, retry=True)

        mocked.assert_called_once_with(
            symbol,
            timestamp_from,
            timestamp_to,
            resolution="1h",
        )
        timestamps = list(
            ExchangeCandleData.objects.filter(symbol=symbol).values_list(
                "timestamp",
                flat=True,
            )
        )
        self.assertEqual(timestamps, [timestamp_from + pd.Timedelta("1h")])
