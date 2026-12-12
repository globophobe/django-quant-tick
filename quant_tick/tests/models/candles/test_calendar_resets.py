from decimal import Decimal
from unittest.mock import patch

import pandas as pd

from quant_tick.constants import FileData
from quant_tick.models import (
    AdaptiveCandle,
    CandleCache,
    CandleData,
    ConstantCandle,
    TradeData,
)
from quant_tick.services.aggregate_candles import (
    MAX_CALLBACK_CANDLE_GAP,
    aggregate_candle_data,
)

from .base import (
    DAY,
    HOUR,
    MINUTE,
    CandleCheckpointTestCase,
    collect_derived,
    ticks,
    write,
)


class CalendarResetTest(CandleCheckpointTestCase):
    def test_threshold_resume_matches_a_fresh_build_across_a_daily_reset(self):
        sym, candle = self.model(
            ConstantCandle, sample_type="notional", target_value=3, cache_reset="day"
        )
        midnight = DAY + 24 * HOUR
        for minute, prices in (
            (-3, [30, 40, 50]),
            (-1, [60]),
            (0, [11, 12, 13, 14]),
            (1, [15, 16]),
        ):
            at = midnight + minute * MINUTE
            write(
                sym,
                at,
                MINUTE,
                ticks(prices, start=at, offsets=range(1, len(prices) + 1)),
            )
        candle.candles(midnight - 3 * MINUTE, midnight + MINUTE, max_gap=MINUTE)
        collect_derived(candle, midnight + MINUTE, midnight + 2 * MINUTE)
        result = self.state(candle)
        self.assertEqual([row[1] for row in result], [3, 1, 3, 3])
        fresh = ConstantCandle.objects.create(symbol=sym, json_data=candle.json_data)
        fresh.candles(midnight - 3 * MINUTE, midnight + 2 * MINUTE, max_gap=MINUTE)
        self.assertEqual(self.state(fresh), result)

    def test_january_callback_retry_emits_the_pending_december_candle(self):
        january = pd.Timestamp("2026-01-01T00:00Z")
        december = january - 24 * HOUR
        empty = ticks([1]).iloc[:0]
        for cls, tail, partial_repair, exact, tied in (
            (ConstantCandle, False, False, False, False),
            (AdaptiveCandle, False, False, False, False),
            (ConstantCandle, True, False, False, False),
            (AdaptiveCandle, True, False, False, False),
            (ConstantCandle, True, True, False, False),
            (AdaptiveCandle, True, True, False, False),
            (ConstantCandle, True, True, True, False),
            (AdaptiveCandle, True, True, True, False),
            (ConstantCandle, True, True, False, True),
            (AdaptiveCandle, True, True, False, True),
        ):
            with self.subTest(
                kind=cls.__name__,
                tail=tail,
                partial=partial_repair,
                exact=exact,
                tied=tied,
            ):
                config = (
                    {"target_value": 3}
                    if cls is ConstantCandle
                    else {
                        "moving_average_number_of_days": 7,
                        "target_candles_per_day": 1,
                    }
                )
                symbol = self.get_symbol(
                    api_symbol=f"new-year-{cls.__name__}-{tail}-{partial_repair}-{exact}-{tied}"
                )
                candle = cls.objects.create(
                    symbol=symbol,
                    json_data={
                        "source_data": FileData.RAW,
                        "sample_type": "notional",
                        "cache_reset": "year",
                        **config,
                    },
                )
                if cls is AdaptiveCandle:
                    for offset in range(7, 0, -1):
                        at = december - offset * 24 * HOUR
                        write(symbol, at, 24 * HOUR, ticks([50, 51, 52], start=at))
                    for hour in range(23):
                        write(symbol, december + hour * HOUR, HOUR, empty)
                    for minute in range(58):
                        write(
                            symbol,
                            december + 23 * HOUR + minute * MINUTE,
                            MINUTE,
                            empty,
                        )
                start = january - 2 * MINUTE
                prices = [10, 20, 30] if exact else [10, 20, 30, 40, 50]
                offsets = [0] * len(prices) if tied else range(len(prices))
                write(
                    symbol, start, MINUTE, ticks(prices, start=start, offsets=offsets)
                )
                if tail:
                    at = january - MINUTE
                    write(
                        symbol,
                        at,
                        MINUTE,
                        ticks([60, 61, 62] if exact else [60], start=at),
                    )
                if partial_repair:
                    write(symbol, january, MINUTE, ticks([70, 80, 90], start=january))
                    candle.candles(start, january + MINUTE, max_gap=MINUTE)
                    write(
                        symbol,
                        start,
                        MINUTE,
                        ticks(
                            [price + 1 for price in prices],
                            start=start,
                            offsets=offsets,
                        ),
                    )
                collect_derived(candle, start, january - MINUTE)
                saved = list(CandleData.objects.filter(candle=candle).values())
                write(symbol, january, MINUTE, ticks([60, 70, 80, 90], start=january))
                end = january + MINUTE
                with patch(
                    "quant_tick.services.aggregate_candles.get_current_time",
                    return_value=end,
                ):
                    result = aggregate_candle_data(
                        [
                            {
                                "exchange": symbol.exchange,
                                "api_symbol": symbol.api_symbol,
                                "timestamp_from": january,
                            }
                        ]
                    )
                self.assertEqual(result, {"ok": True, "processed": 1})
                if not tied:
                    self.assertEqual(
                        list(
                            CandleData.objects.filter(
                                pk__in=[row["id"] for row in saved]
                            ).values()
                        ),
                        saved,
                    )
                fresh = cls.objects.create(symbol=symbol, json_data=candle.json_data)
                fresh.candles(start, end, max_gap=MAX_CALLBACK_CANDLE_GAP)
                self.assertEqual(
                    list(candle.get_candle_data()), list(fresh.get_candle_data())
                )

    def test_january_repair_preserves_december_candle_across_tolerated_gap(self):
        january = pd.Timestamp("2026-01-01T00:00Z")
        december = january - 24 * HOUR
        empty = ticks([1]).iloc[:0]
        for cls in (ConstantCandle, AdaptiveCandle):
            with self.subTest(kind=cls.__name__):
                config = (
                    {"target_value": 2}
                    if cls is ConstantCandle
                    else {
                        "moving_average_number_of_days": 7,
                        "target_candles_per_day": 1,
                    }
                )
                symbol, candle = self.model(
                    cls, sample_type="notional", cache_reset="year", **config
                )
                for offset in range(7, 0, -1):
                    at = december - offset * 24 * HOUR
                    write(symbol, at, 24 * HOUR, ticks([80, 90], start=at))
                for hour in range(23):
                    write(symbol, december + hour * HOUR, HOUR, empty)
                for minute in range(59):
                    at = december + 23 * HOUR + minute * MINUTE
                    frame = ticks([100], start=at) if minute == 58 else empty
                    write(symbol, at, MINUTE, frame)
                write(symbol, january, MINUTE, ticks([110], start=january))
                candle.candles(january - 2 * MINUTE, january + MINUTE, max_gap=MINUTE)
                saved = list(CandleData.objects.filter(candle=candle).values())
                self.assertEqual(len(saved), 1)
                self.assertTrue(saved[0]["incomplete"])
                write(symbol, january, MINUTE, ticks([999], start=january))
                collect_derived(candle, january, january + MINUTE)
                self.assertEqual(
                    list(CandleData.objects.filter(candle=candle).values()), saved
                )
                candle.candles(january, january + MINUTE, max_gap=MINUTE)
                cache = CandleCache.objects.filter(candle=candle).latest("timestamp")
                self.assertEqual(cache.json_data["next"]["high"], 999)

    def test_january_callback_retry_preserves_completed_december_shared_opening(self):
        january = pd.Timestamp("2026-01-01T00:00Z")
        for gap, tied in ((True, True), (True, False), (False, True)):
            with self.subTest(gap=gap, tied=tied):
                symbol, candle = self.model(
                    ConstantCandle,
                    sample_type="notional",
                    target_value=3,
                    cache_reset="year",
                )
                december = january - (2 if gap else 1) * MINUTE
                write(
                    symbol,
                    december,
                    MINUTE,
                    ticks(
                        [10, 20, 30, 40, 50],
                        start=december,
                        offsets=[0] * 5 if tied else range(5),
                    ),
                )
                write(symbol, january, MINUTE, ticks([60, 70, 80], start=january))
                end = january + MINUTE
                candle.candles(december, end, max_gap=MINUTE)
                saved = self.state(candle)
                december_rows = list(
                    CandleData.objects.filter(candle=candle, timestamp__lt=january)
                    .order_by("pk")
                    .values()
                )
                with patch(
                    "quant_tick.services.aggregate_candles.get_current_time",
                    return_value=end,
                ):
                    result = aggregate_candle_data(
                        [
                            {
                                "exchange": symbol.exchange,
                                "api_symbol": symbol.api_symbol,
                                "timestamp_from": january,
                            }
                        ]
                    )
                self.assertEqual(result, {"ok": True, "processed": 1})
                self.assertEqual(self.state(candle), saved)
                self.assertEqual(
                    list(
                        CandleData.objects.filter(candle=candle, timestamp__lt=january)
                        .order_by("pk")
                        .values()
                    ),
                    december_rows,
                )

    def test_yearly_reset_appends_without_replaying_december(self):
        january = pd.Timestamp("2027-01-01T00:00Z")
        day = 24 * HOUR
        december = january - day
        end = january + day
        for kind, extra in (
            (ConstantCandle, {"target_value": 2}),
            (
                AdaptiveCandle,
                {"moving_average_number_of_days": 7, "target_candles_per_day": 1},
            ),
        ):
            with (
                self.subTest(kind=kind.__name__),
                patch("quant_tick.models.candles.get_current_time", return_value=end),
            ):
                symbol, candle = self.model(
                    kind, sample_type="notional", cache_reset="year", **extra
                )
                for offset in range(7, 0, -1):
                    at = december - offset * day
                    write(symbol, at, day, ticks([90, 95], start=at))
                write(symbol, december, day, ticks([100, 110, 120], start=december))
                candle.candles(december, january)
                saved = list(CandleData.objects.filter(candle=candle).values())
                self.assertTrue(saved)
                write(symbol, january, day, ticks([130, 140, 150], start=january))
                original = TradeData.get_data_frame
                reads = []

                def read(row, *args, _reads=reads, _original=original, **kwargs):
                    _reads.append(row.timestamp)
                    return _original(row, *args, **kwargs)

                with patch.object(TradeData, "get_data_frame", read):
                    candle.candles(january, end)
                self.assertEqual(reads, [january])
                self.assertEqual(
                    list(
                        CandleData.objects.filter(
                            candle=candle, timestamp__lt=january
                        ).values()
                    ),
                    saved,
                )
                self.assertEqual(
                    CandleData.objects.filter(candle=candle, timestamp__gte=january)
                    .earliest("timestamp")
                    .timestamp,
                    january,
                )
                if kind is AdaptiveCandle:
                    self.assertEqual(
                        CandleCache.objects.filter(candle=candle)
                        .latest("timestamp")
                        .json_data["target_value"],
                        Decimal(15) / 7,
                    )
