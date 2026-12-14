from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd
import time_machine
from django.test import TestCase

from quant_tick.constants import Frequency
from quant_tick.models import CandleCache, CandleData, TradeData

from .base import BaseTimeBasedCandleTest


class AggregationWindowCases(BaseTimeBasedCandleTest):
    def setUp(self):
        super().setUp()
        self.step = pd.Timedelta(self.window)

    def test_retry_preserves_the_single_candle_and_checkpoint(self):
        start = self.timestamp_from
        end = start + self.step
        self.write_trade_data(start, end, self.get_filtered(start))
        self.candle.candles(start, end)
        original = list(self.candle.get_candle_data())
        self.assertEqual([bar["timestamp"] for bar in original], [start])

        self.candle.candles(start, end, retry=True)
        self.assertEqual(list(self.candle.get_candle_data()), original)
        self.assertEqual(CandleCache.objects.count(), 1)

    def test_adjacent_partitions_produce_separate_candles(self):
        first = self.timestamp_from
        second = first + self.step
        for start, price, size, side in ((first, 5, 1, 1), (second, 6, 2, -1)):
            frame = self.get_filtered(
                start, price=Decimal(price), notional=Decimal(size), tick_rule=side
            )
            self.write_trade_data(start, start + self.step, frame)

        self.candle.candles(first, second + self.step)
        self.assertEqual(
            [(bar["timestamp"], bar["close"]) for bar in self.candle.get_candle_data()],
            [(first, 5), (second, 6)],
        )

    def test_empty_partition_keeps_the_next_candle_on_schedule(self):
        start = self.timestamp_from
        third = start + 2 * self.step
        self.write_trade_data(start, start + self.step, self.get_filtered(start))
        TradeData.objects.create(
            symbol=self.symbol,
            timestamp=start + self.step,
            frequency=self.step // pd.Timedelta("1min"),
        )
        self.write_trade_data(third, third + self.step, self.get_filtered(third))

        self.candle.candles(start, third + self.step)
        self.assertEqual(
            list(CandleData.objects.values_list("timestamp", flat=True)),
            [start, third],
        )


@time_machine.travel(datetime(2009, 1, 4, 0, 3, tzinfo=UTC), tick=False)
class TimeBasedMinuteFrequencyCandleTest(AggregationWindowCases, TestCase):
    window = "1min"

    def test_iter_all_resumes_inside_compacted_trade_data(self):
        TradeData.objects.create(
            symbol=self.symbol,
            timestamp=self.timestamp_from,
            frequency=Frequency.DAY,
            raw_data=TradeData.prepare_data(
                self.get_raw(self.timestamp_from + pd.Timedelta("1min"))
            ),
            ok=True,
        )
        timestamp_from = self.timestamp_from + pd.Timedelta("1min")
        timestamp_to = self.timestamp_from + pd.Timedelta("3min")

        values = list(self.candle.iter_all(timestamp_from, timestamp_to))

        self.assertEqual(len(values), 1)
        self.assertEqual(values[0][0], timestamp_from)
        self.assertEqual(values[0][1], timestamp_to)


@time_machine.travel(datetime(2009, 1, 4, 3, tzinfo=UTC), tick=False)
class TimeBasedHourFrequencyCandleTest(AggregationWindowCases, TestCase):
    window = "1h"
