from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd
import time_machine
from django.test import TestCase

from quant_tick.constants import Frequency
from quant_tick.lib import aggregate_candle, get_next_cache
from quant_tick.models import CandleCache, CandleData, TradeData

from ..base import BaseHourIteratorTest
from .base import BaseTimeBasedCandleTest


class TwoPartitionCacheCases(BaseTimeBasedCandleTest):
    def test_first_partition_is_cached_and_second_completes_the_candle(self):
        start = self.timestamp_from
        step = pd.Timedelta(self.window) / 2
        middle, end = start + step, start + 2 * step
        first = self.get_filtered(
            start, price=Decimal(5), notional=Decimal(1), tick_rule=1
        )
        second = self.get_filtered(
            middle, price=Decimal(6), notional=Decimal(2), tick_rule=-1
        )
        self.write_trade_data(start, middle, first)
        self.write_trade_data(middle, end, second)

        self.candle.candles(start, middle)
        self.assertFalse(CandleData.objects.exists())
        self.assertEqual(
            CandleCache.objects.get().json_data["next"], aggregate_candle(first)
        )

        self.candle.candles(middle, end)
        self.assertEqual(CandleData.objects.get().timestamp, start)
        self.assert_combined_candle([first, second])
        self.assertEqual(CandleCache.objects.count(), 2)
        self.assertEqual(
            CandleCache.objects.last().json_data,
            {"next_timestamp": end, "history_from": start},
        )


@time_machine.travel(datetime(2009, 1, 4, 0, 3, tzinfo=UTC), tick=False)
class TimeBasedTwoMinuteFrequencyCandleTest(TwoPartitionCacheCases, TestCase):
    window = "2min"


@time_machine.travel(datetime(2009, 1, 4, 3, tzinfo=UTC), tick=False)
class TimeBasedTwoHourFrequencyCandleTest(TwoPartitionCacheCases, TestCase):
    window = "2h"


@time_machine.travel(datetime(2009, 1, 4, 3, tzinfo=UTC), tick=False)
class TimeBasedHourlyCacheTest(BaseHourIteratorTest, BaseTimeBasedCandleTest, TestCase):
    window = "1h"

    def test_retry_initialize_resumes_available_source_after_its_cache(self):
        TradeData.objects.create(
            symbol=self.symbol,
            timestamp=self.timestamp_from,
            frequency=Frequency.DAY,
            ok=True,
        )
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=self.timestamp_from,
            frequency=Frequency.HOUR,
            json_data={"cache": "before"},
        )
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=self.one_hour_from_now,
            frequency=Frequency.HOUR,
            json_data={"cache": "stale"},
        )
        retry_from = self.one_hour_from_now + pd.Timedelta("42min")

        timestamp_from, timestamp_to, data = self.candle.initialize(
            retry_from,
            self.three_hours_from_now,
            retry=True,
        )

        self.assertEqual(timestamp_from, self.one_hour_from_now)
        self.assertEqual(timestamp_to, self.three_hours_from_now)
        self.assertEqual(
            data, {"cache": "before", "next_timestamp": self.one_hour_from_now}
        )

    def test_retry_deletes_overlapping_cache(self):
        cache_before = CandleCache.objects.create(
            candle=self.candle,
            timestamp=self.timestamp_from,
            frequency=Frequency.HOUR,
            json_data={"cache": "before"},
        )
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=self.one_hour_from_now,
            frequency=Frequency.HOUR,
            json_data={"cache": "overlapping"},
        )
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=self.two_hours_from_now,
            frequency=Frequency.HOUR,
            json_data={"cache": "future"},
        )
        # Collection expands clipped retries to complete fixed windows first.
        self.candle.on_retry(self.one_hour_from_now, self.three_hours_from_now)

        self.assertEqual(list(CandleCache.objects.all()), [cache_before])

    def test_candle_cache_created_from_trade_in_the_first_minute(self):
        filtered = self.get_filtered(self.timestamp_from)
        one_minute_from_now = self.timestamp_from + pd.Timedelta("1min")
        self.write_trade_data(self.timestamp_from, one_minute_from_now, filtered)
        self.candle.candles(self.timestamp_from, one_minute_from_now)
        self.assertFalse(CandleData.objects.exists())
        candle_cache = CandleCache.objects.all()
        self.assertEqual(candle_cache.count(), 1)
        candle = aggregate_candle(filtered)
        self.assertEqual(candle_cache.first().json_data["next"], candle)

    def test_one_candle_from_trade_with_existing_one_minute_candle_cache(self):
        filtered_1 = self.get_filtered(
            self.timestamp_from, price=Decimal(5), notional=Decimal(1), tick_rule=1
        )
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=self.timestamp_from,
            frequency=Frequency.MINUTE,
            json_data=get_next_cache(filtered_1, {}),
        )
        one_minute_from_now = self.timestamp_from + pd.Timedelta("1min")
        filtered_2 = self.get_filtered(
            one_minute_from_now, price=Decimal(6), notional=Decimal(2), tick_rule=-1
        )
        self.write_trade_data(
            self.timestamp_from,
            self.one_hour_from_now,
            pd.concat([filtered_1, filtered_2], ignore_index=True),
        )
        self.candle.candles(self.timestamp_from, self.one_hour_from_now)
        candle_data = CandleData.objects.all()
        self.assertEqual(candle_data.count(), 1)
        self.assertEqual(candle_data[0].timestamp, self.timestamp_from)
        self.assert_combined_candle([filtered_1, filtered_2])
        self.assertEqual(
            CandleCache.objects.last().json_data,
            {
                "next_timestamp": self.one_hour_from_now,
                "history_from": self.timestamp_from,
            },
        )
