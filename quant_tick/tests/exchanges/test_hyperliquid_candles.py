import os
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
    def test_overlapping_retries_keep_one_native_or_fallback_interval(self):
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
            for legacy in (False, True):
                with self.subTest(native_first=native_first, legacy=legacy):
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
                            if legacy:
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
        cutoff = before.floor("min") - pd.Timedelta(minutes=5000)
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
        cutoff = now - pd.Timedelta(hours=5000)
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
                    retry(symbol, cutoff)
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
                expected = [
                    start,
                    cutoff if vendor else start + pd.Timedelta(hours=1),
                    cutoff + pd.Timedelta(hours=1),
                ]
                self.assertEqual([row.timestamp for row in rows], expected)
                self.assertEqual(rows[0].close, Decimal("1.5"))
                self.assertEqual(rows[-1].close, Decimal(7))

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
