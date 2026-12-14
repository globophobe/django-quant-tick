import pandas as pd
from django.test import TestCase

from quant_tick.constants import Frequency, SampleType
from quant_tick.lib import get_current_time, get_min_time, get_previous_time
from quant_tick.models import Candle, CandleCache
from quant_tick.storage import convert_candle_cache_to_daily
from quant_tick.tests.base import BaseSymbolTest


class CandleCacheStorageTest(BaseSymbolTest, TestCase):
    def setUp(self):
        super().setUp()
        self.candle = Candle.objects.create(
            symbol=self.get_symbol(), json_data={"sample_type": SampleType.NOTIONAL}
        )

    def test_incomplete_day_does_not_scan_compacted_history(self):
        start = get_min_time(get_current_time(), "1d") - pd.Timedelta("91d")
        CandleCache.objects.create(
            candle=self.candle, timestamp=start, frequency=60, json_data={}
        )
        CandleCache.objects.bulk_create(
            [
                CandleCache(
                    candle=self.candle,
                    timestamp=start + pd.Timedelta(days=i),
                    frequency=1440,
                    json_data={},
                )
                for i in range(1, 91)
            ]
        )
        for _ in range(2):
            with self.assertNumQueries(1):
                convert_candle_cache_to_daily(self.candle)

    def test_convert_candle_cache_to_daily(self):
        timestamp_to = get_min_time(get_current_time(), value="1d")
        timestamp_from = get_previous_time(timestamp_to, value="1d")
        total = 24
        target_value = 25
        for value in range(total):
            ts = timestamp_from + pd.Timedelta(f"{value}h")
            val = value + 1
            expected_next = {
                "open": 0,
                "high": val,
                "low": -val,
                "close": 1,
                "volume": val * 1000,
                "buyVolume": val * 500,
                "notional": val * 100,
                "buyNotional": val * 50,
                "ticks": val * 10,
                "buyTicks": val * 5,
            }
            CandleCache.objects.create(
                candle=self.candle,
                timestamp=ts,
                frequency=Frequency.HOUR,
                json_data={
                    "sample_value": val,
                    "target_value": target_value,
                    "next": expected_next,
                },
            )
        convert_candle_cache_to_daily(self.candle)
        candle_cache = CandleCache.objects.filter(candle=self.candle)
        self.assertFalse(candle_cache.filter(frequency=Frequency.HOUR).exists())
        daily = candle_cache.filter(frequency=Frequency.DAY)
        self.assertEqual(daily.count(), 1)
        daily = daily[0]
        self.assertEqual(daily.timestamp, timestamp_from)
        self.assertEqual(daily.json_data["sample_value"], total)
        self.assertEqual(daily.json_data["target_value"], target_value)
        self.assertEqual(daily.json_data["next"], expected_next)

    def test_candle_cache_is_not_converted_to_daily_without_all_timestamps(self):
        timestamp_to = get_min_time(get_current_time(), value="1d")
        timestamp_from = get_previous_time(timestamp_to, value="1d")
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=timestamp_from,
            frequency=Frequency.HOUR,
            json_data={"sample_value": 0},
        )
        convert_candle_cache_to_daily(self.candle)
        candle_cache = CandleCache.objects.filter(candle=self.candle)
        self.assertFalse(candle_cache.filter(frequency=Frequency.DAY).exists())
        self.assertEqual(candle_cache.filter(frequency=Frequency.HOUR).count(), 1)

    def test_convert_candle_cache_to_daily_with_existing_daily_cache(self):
        timestamp_to = get_min_time(get_current_time(), value="1d")
        day_three_from = get_previous_time(timestamp_to, value="3d")
        day_two_from = get_previous_time(timestamp_to, value="2d")
        CandleCache.objects.create(
            candle=self.candle,
            timestamp=timestamp_to,
            frequency=Frequency.DAY,
            json_data={"sample_value": 24},
        )
        for day_from in (day_three_from, day_two_from):
            for hour in range(24):
                CandleCache.objects.create(
                    candle=self.candle,
                    timestamp=day_from + pd.Timedelta(f"{hour}h"),
                    frequency=Frequency.HOUR,
                    json_data={"sample_value": hour + 1},
                )

        convert_candle_cache_to_daily(self.candle)

        candle_cache = CandleCache.objects.filter(candle=self.candle)
        self.assertEqual(candle_cache.filter(frequency=Frequency.DAY).count(), 3)
        self.assertFalse(
            candle_cache.filter(
                frequency=Frequency.HOUR,
                timestamp__gte=day_three_from,
                timestamp__lt=timestamp_to,
            ).exists()
        )

    def test_one_older_rebuilt_day_is_compacted_again(self):
        start = get_min_time(get_current_time(), "1d") - pd.Timedelta("3d")
        for day in (0, 2):
            CandleCache.objects.create(
                candle=self.candle,
                timestamp=start + pd.Timedelta(days=day),
                frequency=1440,
                json_data={"sample_value": 0},
            )
        for hour in range(24):
            CandleCache.objects.create(
                candle=self.candle,
                timestamp=start + pd.Timedelta(hours=hour),
                frequency=60,
                json_data={"sample_value": hour + 1},
            )
        for _ in range(2):
            convert_candle_cache_to_daily(self.candle)
            self.assertFalse(
                CandleCache.objects.filter(candle=self.candle, frequency=60).exists()
            )
            self.assertEqual(
                CandleCache.objects.get(
                    candle=self.candle, timestamp=start, frequency=1440
                ).json_data,
                {"sample_value": 24},
            )
