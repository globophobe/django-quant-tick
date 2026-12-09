import json
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import httpx2
import pandas as pd
from django.core.management import call_command
from django.test import SimpleTestCase, TestCase

from quant_tick.constants import Exchange, SymbolType
from quant_tick.exchanges.api import candles_api, exchange_candles, exchange_candles_api
from quant_tick.exchanges.bitfinex.candles import (
    bitfinex_candles,
    get_bitfinex_fetch_time_frame,
)
from quant_tick.models import ExchangeCandleData

from ..base import BaseSymbolTest


class BitfinexCandleRetryTest(BaseSymbolTest, TestCase):
    def test_resampled_retry_preserves_unfinished_candles_with_explicit_offsets(self):
        start = pd.Timestamp("2026-01-05T00:00Z")
        rows = [
            [
                int((start + pd.Timedelta(hours=i)).timestamp() * 1000),
                "100",
                "100",
                "101",
                "99",
                "1",
            ]
            for i in (1, 0)
        ]

        def response(get_url, url, *, timestamp_from, pagination_id):
            limit = int(parse_qs(urlparse(url).query)["limit"][0])
            return [row for row in rows if row[0] <= pagination_id][:limit]

        for zone in ("UTC", "America/New_York", "Asia/Tokyo"):
            with (
                self.subTest(zone=zone),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.get_bitfinex_api_response",
                    side_effect=response,
                ),
                patch("quant_tick.exchanges.bitfinex.candles.throttle_api_requests"),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST", 0
                ),
            ):
                symbol = self.get_symbol(
                    exchange=Exchange.BITFINEX, api_symbol="tBTCUSD"
                )
                end = (start + pd.Timedelta(hours=2)).tz_convert(zone)
                exchange_candles(symbol, start.tz_convert(zone), end, resolution=120)
                saved = list(ExchangeCandleData.objects.filter(symbol=symbol).values())
                self.assertEqual(len(saved), 1)
                exchange_candles(
                    symbol,
                    start.tz_convert(zone),
                    (start + pd.Timedelta(minutes=90)).tz_convert(zone),
                    resolution=120,
                    retry=True,
                )
                self.assertEqual(
                    list(ExchangeCandleData.objects.filter(symbol=symbol).values()),
                    saved,
                )

    def test_gap_repairs_preserve_neighbors_and_find_shifted_native_opens(self):
        start = pd.Timestamp("2026-01-05T09:00Z")
        end = start + pd.Timedelta(minutes=6)
        for seconds in (-1, 30):
            with self.subTest(seconds=seconds):
                symbol = self.get_symbol(
                    exchange=Exchange.BITFINEX, api_symbol="tBTCUSD"
                )
                times = [start + pd.Timedelta(minutes=i) for i in (0, 1, 3, 4, 5)]
                rows = [
                    [int(t.timestamp() * 1000), "100", "101", "102", "99", "1"]
                    for t in reversed(times)
                ]

                def response(get_url, url, *, timestamp_from, pagination_id, rows=rows):
                    limit = int(parse_qs(urlparse(url).query)["limit"][0])
                    return [row for row in rows if row[0] <= pagination_id][:limit]

                with (
                    patch(
                        "quant_tick.exchanges.bitfinex.candles.get_bitfinex_api_response",
                        side_effect=response,
                    ),
                    patch(
                        "quant_tick.exchanges.bitfinex.candles.throttle_api_requests"
                    ),
                    patch(
                        "quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST",
                        0,
                    ),
                ):
                    exchange_candles(symbol, start, end, resolution=1)
                    saved = ExchangeCandleData.objects.filter(symbol=symbol)
                    self.assertEqual(saved.count(), 5)
                    neighbor = saved.get(timestamp=start + pd.Timedelta(minutes=3))
                    shifted = start + pd.Timedelta(minutes=2, seconds=seconds)
                    # The next response omits the neighbor and includes the new open.
                    rows[:] = [
                        row
                        for row in rows
                        if row[0] != int(neighbor.timestamp.timestamp() * 1000)
                    ]
                    rows.insert(
                        2,
                        [
                            int(shifted.timestamp() * 1000),
                            "100",
                            "101",
                            "102",
                            "99",
                            "1",
                        ],
                    )
                    for _ in range(2):
                        exchange_candles(symbol, start, end, resolution=1)
                        self.assertEqual(saved.count(), 6)
                        self.assertTrue(saved.filter(timestamp=shifted).exists())
                        self.assertTrue(saved.filter(pk=neighbor.pk).exists())

    def test_retry_preserves_reported_values_and_rejects_undecodable_numbers(self):
        symbol = self.get_symbol(
            exchange=Exchange.BITFINEX,
            api_symbol="tBTCUSD",
            exchange_candle_resolution="1m",
        )
        start = pd.Timestamp("2026-01-05T09:00Z")
        source = [
            [int(timestamp.timestamp() * 1000), "100", "101", "102", "99", "1"]
            for timestamp in reversed(pd.date_range(start, periods=6, freq="min"))
        ]
        current = {"rows": source}

        def response(url):
            query = parse_qs(urlparse(url).query)
            end, limit = int(query["end"][0]), int(query["limit"][0])
            page = [row for row in current["rows"] if row[0] <= end][:limit]
            return httpx2.Response(200, content=json.dumps(page).encode())

        def collect():
            call_command(
                "exchange_candles",
                code_name=[symbol.code_name],
                date_from="2026-01-05",
                time_from="09:00",
                date_to="2026-01-05",
                time_to="09:06",
                retry=True,
            )

        with (
            patch("quant_tick.exchanges.bitfinex.api.httpx2.get", side_effect=response),
            patch("quant_tick.exchanges.bitfinex.api.throttle_api_requests"),
            patch("quant_tick.exchanges.bitfinex.api.increment_api_total_requests"),
            patch("quant_tick.exchanges.bitfinex.candles.throttle_api_requests"),
            patch("quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST", 0),
        ):
            collect()
            saved = list(ExchangeCandleData.objects.filter(symbol=symbol).values())
            for changes, decodable, inconsistent_ohlc in (
                ({3: 90, 4: 110}, True, True),
                ({5: -1}, True, False),
                ({2: 0}, True, True),
                ({1: 105}, True, True),
                ({4: -1}, True, False),
                ({1: 0, 2: -1, 3: 0, 4: -10}, True, False),
                ({1: True}, False, False),
                ({3: "NaN"}, False, False),
                ({5: "Infinity"}, False, False),
            ):
                check_log = self.assertLogs if inconsistent_ohlc else self.assertNoLogs
                with (
                    self.subTest(changes=changes),
                    check_log("quant_tick.lib.candles", "ERROR"),
                ):
                    page = [row.copy() for row in source]
                    for field, value in changes.items():
                        page[2][field] = value
                    current["rows"] = page
                    if decodable:
                        collect()
                        row = ExchangeCandleData.objects.get(
                            symbol=symbol,
                            timestamp=pd.Timestamp(page[2][0], unit="ms", tz=UTC),
                        )
                        self.assertEqual(
                            [row.open, row.close, row.high, row.low, row.notional],
                            [Decimal(str(value)) for value in page[2][1:]],
                        )
                        saved = list(
                            ExchangeCandleData.objects.filter(symbol=symbol).values()
                        )
                        self.assertEqual(len(saved), 6)
                    else:
                        with self.assertRaisesRegex(
                            ValueError, "Invalid Bitfinex candle"
                        ):
                            collect()
                        self.assertEqual(
                            list(
                                ExchangeCandleData.objects.filter(
                                    symbol=symbol
                                ).values()
                            ),
                            saved,
                        )

    def test_retry_rejects_malformed_http_200_pages_without_deleting_candles(self):
        symbol = self.get_symbol(
            exchange=Exchange.BITFINEX,
            api_symbol="tBTCUSD",
            exchange_candle_resolution="1m",
        )
        start = pd.Timestamp("2026-01-05T09:00Z")
        ExchangeCandleData.objects.bulk_create(
            [
                ExchangeCandleData(
                    symbol=symbol,
                    frequency=1,
                    timestamp=timestamp,
                    open=100,
                    high=102,
                    low=99,
                    close=101,
                    notional=1,
                )
                for timestamp in pd.date_range(start, periods=6, freq="min")
            ]
        )
        saved = list(ExchangeCandleData.objects.filter(symbol=symbol).values())
        for body in ({}, "", None, False, {"error": "unavailable"}, [1], [[1, 2]]):
            with (
                self.subTest(body=body),
                patch(
                    "quant_tick.exchanges.bitfinex.api.httpx2.get",
                    return_value=httpx2.Response(
                        200, content=json.dumps(body).encode()
                    ),
                ) as request,
                patch("quant_tick.exchanges.bitfinex.api.throttle_api_requests"),
                patch("quant_tick.exchanges.bitfinex.api.increment_api_total_requests"),
                patch("quant_tick.exchanges.bitfinex.candles.throttle_api_requests"),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST", 0
                ),
            ):
                with self.assertRaisesRegex(ValueError, "Invalid Bitfinex candle page"):
                    call_command(
                        "exchange_candles",
                        code_name=[symbol.code_name],
                        date_from="2026-01-05",
                        time_from="09:00",
                        date_to="2026-01-05",
                        time_to="09:06",
                        retry=True,
                    )
                request.assert_called_once()
                self.assertEqual(
                    list(ExchangeCandleData.objects.filter(symbol=symbol).values()),
                    saved,
                )

    def test_retry_preserves_saved_candles_when_pagination_is_inconsistent(self):
        start = pd.Timestamp("2026-12-03T09:00:00Z")
        source = [
            [
                int((start + pd.Timedelta(minutes=minute)).timestamp() * 1000),
                "100",
                "100",
                "101",
                "99",
                "1",
            ]
            for minute in reversed(range(6))
        ]
        duplicate = [*source[:3], source[2], *source[3:]]
        oldest_duplicate = [*source, [source[-1][0], "100", "100", "101", "99", "9"]]
        unordered = [row.copy() for row in source]
        unordered[2], unordered[3] = unordered[3], unordered[2]
        malformed_sources = [duplicate, oldest_duplicate, unordered]
        old = source[-1].copy()
        old[0] -= int(pd.Timedelta(days=3).total_seconds() * 1000)
        older = [old[0] - 60_000, *old[1:]]
        malformed_sources.append([source[0], old, *source[1:4], older, *source[4:]])
        for resolution in ("1m", "2m"):
            symbol = self.get_symbol(
                exchange=Exchange.BITFINEX,
                api_symbol="tBTCUSD",
                exchange_candle_resolution=resolution,
            )
            args = (
                "exchange_candles",
                "--code-name",
                symbol.code_name,
                "--date-from",
                "2026-12-03",
                "--time-from",
                "09:00",
                "--date-to",
                "2026-12-03",
                "--time-to",
                "09:06",
                "--retry",
            )
            current_source = {"rows": source}

            def response(
                get_url, url, *, timestamp_from, pagination_id, data=current_source
            ):
                limit = int(parse_qs(urlparse(url).query)["limit"][0])
                return [row for row in data["rows"] if row[0] <= pagination_id][:limit]

            with (
                patch("quant_tick.exchanges.bitfinex.candles.throttle_api_requests"),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST", 0
                ),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.get_bitfinex_api_response",
                    side_effect=response,
                ),
            ):
                call_command(*args)
                ExchangeCandleData.objects.create(
                    symbol=symbol,
                    frequency=1 if resolution == "1m" else 2,
                    timestamp=start + pd.Timedelta("5min30s"),
                    open=999,
                    high=999,
                    low=999,
                    close=999,
                )
                call_command(*args)
                saved = list(ExchangeCandleData.objects.filter(symbol=symbol).values())
                # The native 09:05:30 observation closes outside this request.
                # DQT's derived 2-minute buckets still replace their whole grid.
                self.assertEqual(len(saved), 7 if resolution == "1m" else 3)
                for malformed in malformed_sources:
                    with self.subTest(resolution=resolution, source=malformed):
                        current_source["rows"] = malformed
                        with self.assertRaisesRegex(
                            ValueError, "[Dd]uplicate|aligned|ordered|conflicting"
                        ):
                            call_command(*args)
                        self.assertEqual(
                            list(
                                ExchangeCandleData.objects.filter(
                                    symbol=symbol
                                ).values()
                            ),
                            saved,
                        )

    def test_native_retries_preserve_complete_candles_and_reported_timestamps(self):
        for resolution, first, frequency in (
            ("1m", "2026-01-01", 1),
            ("1W", "2026-01-05", 10080),
            ("14D", "2026-01-01", 20160),
        ):
            with self.subTest(resolution=resolution):
                step = pd.Timedelta(minutes=frequency)
                times = pd.date_range(first, periods=5, freq=step, tz=UTC)
                symbol = self.get_symbol(
                    exchange=Exchange.BITFINEX,
                    api_symbol="tBTCUSD",
                    exchange_candle_resolution=resolution,
                )
                source = [
                    [int(timestamp.timestamp() * 1000), "100", "100", "101", "99", "1"]
                    for timestamp in reversed(times)
                ]
                current_source = {"rows": source}

                def response(
                    get_url, url, *, timestamp_from, pagination_id, data=current_source
                ):
                    limit = int(parse_qs(urlparse(url).query)["limit"][0])
                    return [row for row in data["rows"] if row[0] <= pagination_id][
                        :limit
                    ]

                def collect(
                    end,
                    retry=True,
                    code_name=symbol.code_name,
                    begin=None,
                ):
                    begin = (
                        begin
                        if begin is not None
                        else pd.Timestamp("2026-01-01T00:00Z")
                    )
                    call_command(
                        "exchange_candles",
                        code_name=[code_name],
                        date_from=begin.strftime("%Y-%m-%d"),
                        time_from=begin.strftime("%H:%M"),
                        date_to=end.strftime("%Y-%m-%d"),
                        time_to=end.strftime("%H:%M"),
                        retry=retry,
                    )

                with (
                    patch(
                        "quant_tick.exchanges.bitfinex.candles.throttle_api_requests"
                    ),
                    patch(
                        "quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST",
                        0,
                    ),
                    patch(
                        "quant_tick.exchanges.bitfinex.candles.get_bitfinex_api_response",
                        side_effect=response,
                    ) as request,
                ):
                    end = times[-1] + step
                    collect(end)
                    collect(end)
                    self.assertEqual(
                        list(
                            ExchangeCandleData.objects.filter(
                                symbol=symbol
                            ).values_list("timestamp", flat=True)
                        ),
                        list(times),
                    )
                    current_source["rows"] = []
                    for begin in (
                        times[0],
                        times[0] + pd.Timedelta(days=1),
                        times[0] + pd.Timedelta(minutes=1),
                    ):
                        request.reset_mock()
                        collect(end, retry=False, begin=begin)
                        request.assert_not_called()
                        self.assertEqual(
                            list(
                                ExchangeCandleData.objects.filter(
                                    symbol=symbol
                                ).values_list("timestamp", flat=True)
                            ),
                            list(times),
                        )
                    current_source["rows"] = source
                    for cutoff in (times[3], times[3] + pd.Timedelta(days=1)):
                        collect(cutoff)
                        self.assertEqual(
                            list(
                                ExchangeCandleData.objects.filter(
                                    symbol=symbol
                                ).values_list("timestamp", flat=True)
                            ),
                            list(times),
                        )
                    ExchangeCandleData.objects.filter(
                        symbol=symbol, timestamp=times[2]
                    ).delete()
                    request.reset_mock()
                    collect(end, retry=False, begin=times[0] + step / 2)
                    # The extended gap read fills a page and verifies its boundary.
                    self.assertEqual(request.call_count, 2)
                    self.assertEqual(
                        list(
                            ExchangeCandleData.objects.filter(
                                symbol=symbol
                            ).values_list("timestamp", flat=True)
                        ),
                        list(times),
                    )
                    current_source["rows"] = [row.copy() for row in source]
                    shift = (
                        pd.Timedelta(seconds=30)
                        if frequency == 1
                        else pd.Timedelta(days=1)
                    )
                    current_source["rows"][2][0] += int(shift.total_seconds() * 1000)
                    collect(end)
                    expected_times = list(times)
                    expected_times[2] += shift
                    self.assertEqual(
                        list(
                            ExchangeCandleData.objects.filter(
                                symbol=symbol
                            ).values_list("timestamp", flat=True)
                        ),
                        expected_times,
                    )
                    collect(end, retry=False)
                    self.assertEqual(
                        list(
                            ExchangeCandleData.objects.filter(
                                symbol=symbol
                            ).values_list("timestamp", flat=True)
                        ),
                        expected_times,
                    )


class BitfinexCandleTest(SimpleTestCase):
    def test_full_window_checks_only_the_shared_boundary_in_older_history(self):
        start = pd.Timestamp("2026-01-08T00:00Z")
        end = start + pd.Timedelta(minutes=10000)
        times = pd.date_range(
            start - pd.Timedelta(minutes=10000), periods=20000, freq="min"
        )
        source = [
            [int(timestamp.timestamp() * 1000), "100", "101", "102", "99", "1"]
            for timestamp in reversed(times)
        ]
        older = int((start - pd.Timedelta(days=3)).timestamp() * 1000)
        next(row for row in source if row[0] == older)[0] += 30000
        limits = []

        def response(get_url, url, *, timestamp_from, pagination_id):
            limit = int(parse_qs(urlparse(url).query)["limit"][0])
            limits.append(limit)
            return [row for row in source if row[0] <= pagination_id][:limit]

        with (
            patch("quant_tick.exchanges.bitfinex.candles.throttle_api_requests"),
            patch("quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST", 0),
            patch(
                "quant_tick.exchanges.bitfinex.candles.get_bitfinex_api_response",
                side_effect=response,
            ),
        ):
            frame = bitfinex_candles("tBTCUSD", start, end, time_frame="1m")
            self.assertEqual(limits, [10000, 2])
            self.assertEqual(len(frame), 10000)
            self.assertEqual(frame.index[0], start)
            self.assertEqual(frame.notional.sum(), Decimal(10000))

            # A quiet stretch can make the next older row unrelated to this window.
            source[:] = [
                row
                for row in source
                if row[0] >= int(start.timestamp() * 1000) or row[0] == older + 30000
            ]
            limits.clear()
            frame = bitfinex_candles("tBTCUSD", start, end, time_frame="1m")
            self.assertEqual(limits, [10000, 2])
            self.assertEqual(len(frame), 10000)

            old_row = next(row for row in source if row[0] == older + 30000)
            del old_row[1:]
            limits.clear()
            frame = bitfinex_candles("tBTCUSD", start, end, time_frame="1m")
            self.assertEqual(limits, [10000, 2])
            self.assertEqual(len(frame), 10000)

            boundary = next(
                row for row in source if row[0] == int(start.timestamp() * 1000)
            )
            source.insert(source.index(boundary) + 1, [*boundary[:-1], "9"])
            with self.assertRaisesRegex(ValueError, "Duplicate|conflicting"):
                bitfinex_candles("tBTCUSD", start, end, time_frame="1m")

    def test_native_calendar_candles_keep_their_venue_anchors(self):
        for time_frame, dates in (
            ("1W", ["2026-01-05", "2026-01-12"]),
            ("14D", ["2026-01-01", "2026-01-15"]),
            ("1M", ["2026-01-01", "2026-02-01"]),
        ):
            source = pd.DataFrame(
                {"notional": [Decimal(1), Decimal(2)]},
                index=pd.DatetimeIndex(dates, tz=UTC, name="timestamp"),
            )
            with (
                self.subTest(time_frame=time_frame),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.fetch_bitfinex_candles",
                    return_value=source,
                ),
            ):
                result = bitfinex_candles(
                    "tBTCUSD",
                    pd.Timestamp("2026-01-01T00:00:00Z"),
                    pd.Timestamp("2026-03-01T00:00:00Z"),
                    time_frame=time_frame,
                )
                pd.testing.assert_frame_equal(result, source)
                source.index = source.index + pd.Timedelta(days=1)
                result = bitfinex_candles(
                    "tBTCUSD",
                    pd.Timestamp("2026-01-01T00:00:00Z"),
                    pd.Timestamp("2026-04-01T00:00:00Z"),
                    time_frame=time_frame,
                )
                pd.testing.assert_frame_equal(result, source)

    def test_get_bitfinex_fetch_time_frame_uses_hourly_fetch_for_2h(self):
        target_minutes, fetch_time_frame = get_bitfinex_fetch_time_frame("2h")

        self.assertEqual(target_minutes, 120)
        self.assertEqual(fetch_time_frame, "1h")

    def test_get_bitfinex_fetch_time_frame_has_12h(self):
        target_minutes, fetch_time_frame = get_bitfinex_fetch_time_frame("12h")

        self.assertEqual(target_minutes, 720)
        self.assertEqual(fetch_time_frame, "12h")

        # A fixed 21-day target cannot use Monday-anchored native weekly bars.
        self.assertEqual(get_bitfinex_fetch_time_frame("21D"), (30240, "1D"))

    def test_pagination_does_not_repeat_inclusive_boundary_candles(self):
        start = pd.Timestamp("2026-04-01T00:00:00Z")
        end = start + pd.Timedelta("6min")
        source = [
            [
                int((start + pd.Timedelta(minutes=minute)).timestamp() * 1000),
                "100",
                "100",
                "100",
                "100",
                str(quantity),
            ]
            for minute, quantity in ((4, 3), (2, 7), (0, 5))
        ]

        def response(get_url, url, *, timestamp_from, pagination_id):
            return [row for row in source if row[0] <= pagination_id][:2]

        for resolution in ("1m", "2m"):
            with (
                self.subTest(resolution=resolution),
                patch("quant_tick.exchanges.bitfinex.candles.CANDLE_MAX_RESULTS", 2),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.MIN_ELAPSED_PER_REQUEST", 0
                ),
                patch("quant_tick.exchanges.bitfinex.candles.throttle_api_requests"),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.get_bitfinex_api_response",
                    side_effect=response,
                ) as request,
            ):
                frame = bitfinex_candles("tBTCUSD", start, end, resolution=resolution)
            self.assertEqual(request.call_count, 3)
            self.assertEqual(request.call_args.kwargs["pagination_id"], source[-1][0])
            self.assertEqual(
                frame.index.tolist(), list(pd.date_range(start, periods=3, freq="2min"))
            )
            self.assertEqual(
                frame.notional.tolist(), [Decimal(5), Decimal(7), Decimal(3)]
            )

    def test_bitfinex_candles_resamples_to_requested_2h_resolution(self):
        timestamp_from = datetime(2026, 4, 1, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 1, 2, tzinfo=UTC)
        source_candles = pd.DataFrame(
            [
                {
                    "timestamp": timestamp_from + pd.Timedelta(f"{hour}h"),
                    "open": Decimal(str(hour + 1)),
                    "high": Decimal(str(hour + 11)),
                    "low": Decimal(str(hour)),
                    "close": Decimal(str(hour + 2)),
                    "notional": Decimal(10),
                }
                for hour in range(2)
            ]
        ).set_index("timestamp")

        with patch(
            "quant_tick.exchanges.bitfinex.candles.fetch_bitfinex_candles",
            return_value=source_candles,
        ) as fetch:
            result = bitfinex_candles(
                "tBTCUSD",
                timestamp_from,
                timestamp_to,
                resolution="2h",
            )

        fetch.assert_called_once_with(
            "tBTCUSD",
            timestamp_from,
            timestamp_to,
            time_frame="1h",
            log_format=None,
        )
        self.assertEqual(list(result.index), [timestamp_from])
        candle = result.iloc[0]
        self.assertEqual(candle.open, Decimal(1))
        self.assertEqual(candle.high, Decimal(12))
        self.assertEqual(candle.low, Decimal(0))
        self.assertEqual(candle.close, Decimal(3))
        self.assertEqual(candle.notional, Decimal(20))

        for hour in range(2):
            quiet_hour = source_candles.iloc[[hour]]
            with (
                self.subTest(traded_hour=hour),
                patch(
                    "quant_tick.exchanges.bitfinex.candles.fetch_bitfinex_candles",
                    return_value=quiet_hour,
                ),
            ):
                result = bitfinex_candles(
                    "tBTCUSD", timestamp_from, timestamp_to, resolution="2h"
                )
                self.assertEqual(list(result.index), [timestamp_from])
                self.assertEqual(result.iloc[0].to_dict(), quiet_hour.iloc[0].to_dict())
                unfinished = bitfinex_candles(
                    "tBTCUSD",
                    timestamp_from,
                    timestamp_to - pd.Timedelta(minutes=30),
                    resolution="2h",
                )
                self.assertTrue(unfinished.empty)

    def test_candles_api_passes_resolution_to_bitfinex(self):
        symbol = SimpleNamespace(exchange=Exchange.BITFINEX, api_symbol="tBTCUSD")
        timestamp_from = datetime(2026, 4, 1, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 2, tzinfo=UTC)
        expected = pd.DataFrame([])

        with patch(
            "quant_tick.exchanges.api.bitfinex_candles",
            return_value=expected,
        ) as mocked:
            result = candles_api(
                symbol,
                timestamp_from,
                timestamp_to,
                resolution="2h",
            )

        mocked.assert_called_once_with(
            "tBTCUSD",
            timestamp_from=timestamp_from,
            timestamp_to=timestamp_to,
            resolution="2h",
        )
        self.assertTrue(result.equals(expected))

    def test_exchange_candles_api_uses_bitfinex_perp_symbol_resolution(self):
        symbol = SimpleNamespace(
            exchange=Exchange.BITFINEX,
            api_symbol="tBTCF0:USTF0",
            symbol_type=SymbolType.PERPETUAL,
            exchange_candle_resolution="1h",
            clamp_timestamp_range=lambda ts_from, ts_to: (ts_from, ts_to),
        )
        timestamp_from = datetime(2026, 4, 1, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 2, tzinfo=UTC)
        expected = pd.DataFrame([])

        with patch(
            "quant_tick.exchanges.api.bitfinex_candles",
            return_value=expected,
        ) as mocked:
            result = exchange_candles_api(
                symbol,
                timestamp_from,
                timestamp_to,
            )

        mocked.assert_called_once_with(
            "tBTCF0:USTF0",
            timestamp_from=timestamp_from,
            timestamp_to=timestamp_to,
            resolution="1h",
        )
        self.assertTrue(result.equals(expected))
