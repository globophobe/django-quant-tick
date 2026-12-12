from decimal import Decimal
from unittest.mock import patch

import pandas as pd
from django.test import TestCase

from quant_tick.constants import FileData, Frequency
from quant_tick.lib import aggregate_candle, merge_cache
from quant_tick.models import CandleData, TimeBasedCandle, TradeData
from quant_tick.tests.base import BaseWriteTradeDataTest


class TimeBasedCandleFastPathTest(BaseWriteTradeDataTest, TestCase):
    def setUp(self):
        super().setUp()
        self.symbol = self.get_symbol()
        self.start = self.timestamp_from - pd.Timedelta("2d")
        self.day = pd.Timedelta("1d")
        self.config = {
            "source_data": FileData.RAW,
            "window": "1d",
            "min_volume_exponent": 1,
            "min_notional_exponent": 1,
        }

    def daily_trades(self, start, price):
        raw = self.get_raw(
            start, price=Decimal(price), notional=Decimal(1), tick_rule=1
        )
        payload = aggregate_candle(raw, min_volume_exponent=1, min_notional_exponent=1)
        return TradeData.objects.create(
            symbol=self.symbol,
            timestamp=start,
            frequency=Frequency.DAY,
            raw_data=TradeData.prepare_data(raw),
            json_data={"candle": payload},
        )

    def test_daily_summary_requires_complete_metrics(self):
        trades = self.daily_trades(self.start, 1000)
        candle = TimeBasedCandle.objects.create(
            symbol=self.symbol, json_data=self.config
        )
        end = self.start + self.day
        payload = trades.json_data["candle"]
        with patch.object(
            TradeData,
            "get_data_frame",
            side_effect=AssertionError("unexpected parquet read"),
        ):
            self.assertEqual(candle.get_trade_candle(self.start, end, trades), payload)
        for missing in ("roundVolume", "roundBuyNotionalSumVolume"):
            with self.subTest(missing=missing):
                trades.json_data["candle"] = payload.copy()
                del trades.json_data["candle"][missing]
                self.assertIsNone(candle.get_trade_candle(self.start, end, trades))

    def test_daily_summary_requires_matching_settings(self):
        trades = self.daily_trades(self.start, 1000)
        for change in (
            {"source_data": FileData.FILTERED},
            {"min_volume_exponent": 2},
            {"min_notional_exponent": 2},
            {"volume_brackets": [10000, 100000]},
        ):
            with self.subTest(change=change):
                candle = TimeBasedCandle.objects.create(
                    symbol=self.symbol, json_data=self.config | change
                )
                self.assertIsNone(
                    candle.get_trade_candle(self.start, self.start + self.day, trades)
                )

    def test_candles_merge_trade_candles_for_multi_day_window(self):
        first = self.daily_trades(self.start, 1000)
        second = self.daily_trades(self.start + self.day, 2000)
        expected = merge_cache(first.json_data["candle"], second.json_data["candle"])
        candle = TimeBasedCandle.objects.create(
            symbol=self.symbol, json_data=self.config | {"window": "2d"}
        )
        with patch.object(
            TradeData,
            "get_data_frame",
            side_effect=AssertionError("unexpected parquet read"),
        ):
            candle.candles(self.start, self.start + 2 * self.day)

        stored = CandleData.objects.get(candle=candle)
        self.assertEqual(stored.timestamp, self.start)
        self.assertEqual(stored.open, expected["open"])
        self.assertEqual(stored.high, expected["high"])
        self.assertEqual(stored.low, expected["low"])
        self.assertEqual(stored.close, expected["close"])
        self.assertEqual(stored.volume, expected["volume"])
        self.assertEqual(stored.buy_volume, expected["buyVolume"])
        self.assertEqual(stored.notional, expected["notional"])
        self.assertEqual(stored.buy_notional, expected["buyNotional"])
        self.assertEqual(stored.ticks, expected["ticks"])
        self.assertEqual(stored.buy_ticks, expected["buyTicks"])
        self.assertEqual(
            stored.extra_data,
            {
                "roundVolume": expected["roundVolume"],
                "roundBuyVolume": expected["roundBuyVolume"],
                "roundVolumeSumNotional": expected["roundVolumeSumNotional"],
                "roundBuyVolumeSumNotional": expected["roundBuyVolumeSumNotional"],
                "roundNotional": expected["roundNotional"],
                "roundBuyNotional": expected["roundBuyNotional"],
                "roundNotionalSumVolume": expected["roundNotionalSumVolume"],
                "roundBuyNotionalSumVolume": expected["roundBuyNotionalSumVolume"],
            },
        )
