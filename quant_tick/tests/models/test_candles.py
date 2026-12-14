from datetime import UTC, datetime
from decimal import Decimal
from itertools import product
from unittest.mock import patch

import pandas as pd
import time_machine
from django.test import TestCase

from quant_tick.constants import Exchange, FileData, Frequency, SampleType, SymbolType
from quant_tick.exchanges.deribit.controllers import DeribitTrades
from quant_tick.lib import aggregate_candle
from quant_tick.models import (
    AdaptiveCandle,
    Candle,
    CandleCache,
    CandleData,
    ConstantCandle,
    TimeBasedCandle,
    TradeData,
)
from quant_tick.services.task_lease import TaskLeaseLost

from ..base import BaseSymbolTest, BaseWriteTradeDataTest
from .candle_types.base import (
    BaseDayIteratorTest,
    BaseHourIteratorTest,
    BaseTradeDataCandleTest,
)


class CandleDataFrameTest(BaseWriteTradeDataTest, TestCase):
    def setUp(self):
        super().setUp()
        self.timestamp_to = self.timestamp_from + pd.Timedelta("1min")
        self.symbol = self.get_symbol("test")
        self.candle = Candle.objects.create(
            symbol=self.symbol, json_data={"source_data": FileData.RAW}
        )

    def test_get_data_frame(self):
        raw = self.get_raw(self.timestamp_from)
        TradeData.write(
            self.symbol,
            self.timestamp_from,
            self.timestamp_to,
            pd.DataFrame([]),
            raw_trades=raw,
        )
        trade_data = TradeData.objects.all()
        self.assertEqual(trade_data.count(), 1)
        t = trade_data[0]
        data_frame = t.get_data_frame(FileData.RAW)
        df = self.candle.get_data_frame(self.timestamp_from, self.timestamp_to, t)
        self.assertTrue(all(data_frame.columns == df.columns))
        self.assertTrue(all(data_frame == df))

    def test_signed_prices_survive_rebuilds_and_cache_resumes(self):
        start = self.timestamp_from
        end = start + pd.Timedelta(days=1)
        for hour, prices in enumerate(((0, 90), (110,))):
            frame = pd.DataFrame(
                [
                    self.get_random_trade(
                        timestamp=start + pd.Timedelta(hours=hour, seconds=i),
                        price=Decimal(100),
                        notional=Decimal(1),
                        tick_rule=1,
                    )
                    for i in range(len(prices))
                ]
            )
            frame["price"] = frame["volume"] = [Decimal(price) for price in prices]
            rows = TradeData.write(
                self.symbol,
                start + pd.Timedelta(hours=hour),
                start + pd.Timedelta(hours=hour + 1),
                pd.DataFrame([]),
                raw_trades=frame,
            )
            row = rows[0]
            row.json_data = {
                "candle": aggregate_candle(
                    frame, min_volume_exponent=1, min_notional_exponent=1
                )
            }
            row.save(update_fields=["json_data"])
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=self.symbol,
                    timestamp=start + pd.Timedelta(hours=i),
                    frequency=60,
                    ok=True,
                )
                for i in range(2, 24)
            ]
        )
        for kind, mode in product(
            (TimeBasedCandle, ConstantCandle),
            ("retry", "resume", "failed_retry", "failed_spool"),
        ):
            with (
                self.subTest(kind=kind, mode=mode),
                time_machine.travel(end + pd.Timedelta(days=1), tick=False),
            ):
                candle = kind.objects.create(
                    symbol=self.symbol,
                    json_data={
                        "window": "1d",
                        "source_data": FileData.RAW,
                        "min_volume_exponent": 1,
                        "min_notional_exponent": 1,
                        "sample_type": "ticks",
                        "target_value": 3,
                    },
                )
                candle.candles(
                    start, start + pd.Timedelta(hours=1) if mode == "resume" else end
                )
                if mode == "resume":

                    def unconsumed_source(
                        row, field, read_frame=TradeData.get_data_frame
                    ):
                        self.assertNotEqual(row.timestamp, start)
                        return read_frame(row, field)

                    with patch.object(TradeData, "get_data_frame", unconsumed_source):
                        candle.candles(start + pd.Timedelta(hours=1), end)
                elif mode.startswith("failed"):
                    before = list(CandleData.objects.filter(candle=candle).values())
                    caches = list(CandleCache.objects.filter(candle=candle).values())
                    failure = (
                        patch.object(
                            kind,
                            "get_data_frame",
                            side_effect=ValueError("unreadable raw trades"),
                        )
                        if mode == "failed_retry"
                        else patch(
                            "quant_tick.controllers.candles.pickle.load",
                            side_effect=EOFError("truncated prepared candle"),
                        )
                    )
                    with (
                        failure,
                        self.assertRaises((ValueError, EOFError)),
                    ):
                        candle.candles(start, end, retry=True)
                    self.assertEqual(
                        list(CandleData.objects.filter(candle=candle).values()), before
                    )
                    self.assertEqual(
                        list(CandleCache.objects.filter(candle=candle).values()), caches
                    )
                else:
                    candle.candles(start, end, retry=True)
                result = CandleData.objects.get(candle=candle)
                self.assertEqual((result.open, result.close), (0, 110))
                self.assertEqual((result.high, result.low, result.ticks), (110, 0, 3))


class CandleVolumeBracketsTest(BaseWriteTradeDataTest, TestCase):
    def test_inverse_contract_brackets_survive_trade_storage(self):
        symbol = self.get_symbol(
            exchange=Exchange.DERIBIT,
            api_symbol="BTC-PERPETUAL",
            symbol_type=SymbolType.PERPETUAL,
            save_aggregated=True,
        )
        sides = (
            ("buy", "buy", "buy"),
            ("sell", "sell", "sell"),
            ("buy", "sell", "buy"),
            ("sell", "buy", "sell"),
        )
        for case, (directions, threshold) in enumerate(product(sides, (1, 1000))):
            start = (
                self.timestamp_from - pd.Timedelta(days=3) + pd.Timedelta(hours=case)
            )
            end = start + pd.Timedelta(hours=1)
            symbol.significant_trade_filter = threshold
            symbol.save()
            controller = DeribitTrades.__new__(DeribitTrades)
            controller.symbol = symbol
            raw = controller.get_data_frame(
                controller.parse_data(
                    [
                        {
                            "trade_seq": index,
                            "timestamp": int(start.timestamp() * 1000) + index,
                            "direction": direction,
                            "amount": amount,
                            "price": "62500.50",
                        }
                        for index, (amount, direction) in enumerate(
                            zip((10, 1000, 10), directions, strict=True)
                        )
                    ]
                )
            )
            TradeData.write(symbol, start, end, pd.DataFrame([]), raw_trades=raw)
            stored = TradeData.objects.get(symbol=symbol, timestamp=start)
            for source in FileData:
                with self.subTest(
                    directions=directions, source=source, threshold=threshold
                ):
                    frame = stored.get_data_frame(source)
                    ordinary = aggregate_candle(frame)
                    result = aggregate_candle(frame, volume_brackets=[100, 10000])
                    brackets = result.pop("volumeBrackets")
                    self.assertEqual(result, ordinary)
                    compressed = source == FileData.FILTERED and threshold == 1000
                    remainder = brackets["unclassified"]
                    self.assertEqual(remainder["volume"], 20 if compressed else 0)
                    self.assertEqual(remainder["ticks"], 2 if compressed else 0)
                    self.assertTrue(all(value >= 0 for value in remainder.values()))
                    self.assertLessEqual(
                        remainder["buyNotional"], remainder["notional"]
                    )
                    self.assertEqual(
                        [bucket["volume"] for bucket in brackets["buckets"]],
                        [0 if compressed else 20, 1000, 0],
                    )
                    for key in ("notional", "buyNotional"):
                        difference = (
                            sum(bucket[key] for bucket in brackets["buckets"])
                            + remainder[key]
                            - result[key]
                        )
                        self.assertLessEqual(abs(difference), Decimal("1e-28"))
                    candle = TimeBasedCandle.objects.create(
                        symbol=symbol,
                        json_data={
                            "source_data": source,
                            "window": "1h",
                            "volume_brackets": [100, 10000],
                        },
                    )
                    candle.candles(start, end)
                    self.assertEqual(
                        CandleData.objects.filter(candle=candle).count(), 1
                    )

    def test_all_candle_types_preserve_brackets_through_resume_and_retry(self):
        start = self.timestamp_from - pd.Timedelta(days=3)
        middle, end = start + pd.Timedelta(hours=1), start + pd.Timedelta(hours=2)
        symbol = self.get_symbol(save_aggregated=True, significant_trade_filter=1000)
        total_notional = Decimal("4.45")
        TradeData.objects.create(
            symbol=symbol,
            timestamp=start - pd.Timedelta(days=1),
            frequency=Frequency.DAY,
            ok=True,
            json_data={"candle": {"notional": total_notional}},
        )
        for lower, upper, trades in (
            (start, middle, ((900, -1), (1500, 1))),
            (middle, end, ((2000, -1), (50, 1))),
        ):
            raw = pd.DataFrame(
                [
                    self.get_random_trade(
                        timestamp=lower + pd.Timedelta(seconds=index),
                        price=Decimal(1000),
                        notional=Decimal(volume) / 1000,
                        tick_rule=side,
                    )
                    for index, (volume, side) in enumerate(trades)
                ]
            )
            TradeData.write(symbol, lower, upper, pd.DataFrame([]), raw_trades=raw)
        for source in FileData:
            for cls, config in (
                (TimeBasedCandle, {"window": "2h"}),
                (
                    ConstantCandle,
                    {"sample_type": "notional", "target_value": total_notional},
                ),
                (
                    AdaptiveCandle,
                    {
                        "sample_type": "notional",
                        "target_candles_per_day": 1,
                        "moving_average_number_of_days": 1,
                    },
                ),
            ):
                with self.subTest(source=source, candle=cls.__name__):
                    options = {"source_data": source, **config}
                    baseline = cls.objects.create(symbol=symbol, json_data=options)
                    baseline.candles(start, end)
                    expected = list(baseline.get_candle_data())
                    self.assertEqual(len(expected), 1)
                    candle = cls.objects.create(
                        symbol=symbol,
                        json_data={**options, "volume_brackets": [1000, 2000]},
                    )
                    candle.candles(start, middle)
                    self.assertFalse(CandleData.objects.filter(candle=candle).exists())
                    saved_cache = CandleCache.objects.get(candle=candle).json_data[
                        "next"
                    ]["volumeBrackets"]
                    self.assertEqual(saved_cache["buckets"][1]["buyVolume"], 1500)
                    candle = cls.objects.get(pk=candle.pk)
                    candle.candles(middle, end)
                    actual = list(candle.get_candle_data())
                    self.assertEqual(len(actual), 1)
                    brackets = actual[0].pop("volumeBrackets")
                    self.assertEqual(actual, expected)
                    self.assertEqual(brackets["buckets"][1]["buyVolume"], 1500)
                    self.assertEqual(brackets["buckets"][2]["volume"], 2000)
                    remainder = 950 if source == FileData.FILTERED else 0
                    self.assertEqual(brackets["unclassified"]["volume"], remainder)
                    candle.candles(start, end, retry=True)
                    rebuilt = list(candle.get_candle_data())
                    self.assertEqual(rebuilt[0].pop("volumeBrackets"), brackets)
                    self.assertEqual(rebuilt, expected)

    def test_invalid_bracket_config_is_rejected_before_retry_deletion(self):
        candle = ConstantCandle(json_data={"volume_brackets": [2000, 1000]})
        with (
            patch.object(candle, "initialize") as initialize,
            self.assertRaisesRegex(ValueError, "volume_brackets"),
        ):
            candle.candles(self.timestamp_from, self.timestamp_from, retry=True)
        initialize.assert_not_called()


@time_machine.travel(datetime(2009, 1, 4, tzinfo=UTC), tick=False)
class CandleInitializeTest(BaseSymbolTest, BaseDayIteratorTest, TestCase):
    def setUp(self):
        super().setUp()
        self.candle = Candle.objects.create(
            symbol=self.get_symbol(), json_data={"source_data": FileData.RAW}
        )

    def create_candle_cache(self, timestamp: datetime) -> CandleCache:
        return CandleCache.objects.create(
            candle=self.candle, timestamp=timestamp, frequency=Frequency.DAY
        )

    def test_initial_timestamp_from_without_candle_date_from(self):
        timestamp_from, timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now
        )
        self.assertEqual(timestamp_from, self.timestamp_from)
        self.assertEqual(timestamp_to, self.three_days_from_now)

    def test_initial_timestamp_to_is_clamped_by_candle_date_to(self):
        self.candle.date_to = self.two_days_from_now.date()
        cases = (
            (self.one_day_from_now, self.one_day_from_now),
            (self.two_days_from_now, self.two_days_from_now),
            (self.three_days_from_now, self.two_days_from_now),
        )

        for requested_to, expected_to in cases:
            with self.subTest(requested_to=requested_to):
                _timestamp_from, timestamp_to, _data = self.candle.initialize(
                    self.timestamp_from,
                    requested_to,
                )
                self.assertEqual(timestamp_to, expected_to)

    def test_initial_timestamp_from_with_candle_date_from(self):
        self.candle.date_from = self.one_day_from_now.date()
        timestamp_from, _timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now
        )
        self.assertEqual(timestamp_from, self.one_day_from_now)

    def test_initial_timestamp_from_with_symbol_date_from(self):
        symbol = self.candle.symbol
        symbol.date_from = self.one_day_from_now.date()
        symbol.save()
        timestamp_from, timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now
        )
        self.assertEqual(timestamp_from, self.one_day_from_now)
        self.assertEqual(timestamp_to, self.three_days_from_now)

    def test_initial_timestamp_from_uses_later_symbol_or_candle_date_from(self):
        symbol = self.candle.symbol
        symbol.date_from = self.two_days_from_now.date()
        symbol.save()
        self.candle.date_from = self.one_day_from_now.date()
        timestamp_from, timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now
        )
        self.assertEqual(timestamp_from, self.two_days_from_now)
        self.assertEqual(timestamp_to, self.three_days_from_now)

    def test_initial_timestamp_from_skips_before_symbol_date_from(self):
        symbol = self.candle.symbol
        symbol.date_from = self.three_days_from_now.date()
        symbol.save()
        timestamp_from, timestamp_to, data = self.candle.initialize(
            self.timestamp_from, self.two_days_from_now
        )
        self.assertEqual(timestamp_from, self.two_days_from_now)
        self.assertEqual(timestamp_to, self.two_days_from_now)
        self.assertEqual(data, {})

    def test_initial_timestamp_from_with_candle_cache(self):
        for i in range(2):
            self.create_candle_cache(self.timestamp_from + pd.Timedelta(f"{i}d"))
        timestamp_from, timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now
        )
        self.assertEqual(timestamp_from, self.two_days_from_now)
        self.assertEqual(timestamp_to, self.three_days_from_now)

    def test_initial_timestamp_from_with_candle_cache_and_retry(self):
        for i in range(2):
            self.create_candle_cache(self.timestamp_from + pd.Timedelta(f"{i}d"))
        timestamp_from, timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now, retry=True
        )
        self.assertEqual(timestamp_from, self.timestamp_from)
        self.assertEqual(timestamp_to, self.three_days_from_now)

    def test_retry_initial_timestamp_uses_preserved_cache_boundary(self):
        self.create_candle_cache(self.timestamp_from)
        retry_from = self.one_day_from_now + pd.Timedelta("12h")

        timestamp_from, timestamp_to, _ = self.candle.initialize(
            retry_from, self.three_days_from_now, retry=True
        )

        self.assertEqual(timestamp_from, self.one_day_from_now)
        self.assertEqual(timestamp_to, self.three_days_from_now)

    def test_correction_at_hour_end_keeps_the_checkpoint_for_retry(self):
        start = self.timestamp_from + pd.Timedelta("10h")
        end = start + pd.Timedelta("1h")
        checkpoint = CandleCache.objects.create(
            candle=self.candle, timestamp=start, frequency=Frequency.HOUR
        )
        self.assertIsNone(self.candle.get_retry_cache(end - pd.Timedelta("1min"), end))

        Candle.invalidate_from(self.candle.symbol, end, end + pd.Timedelta("1min"))
        self.assertEqual(
            list(CandleCache.objects.filter(candle=self.candle)), [checkpoint]
        )
        self.assertEqual(
            self.candle.get_retry_cache(end, end + pd.Timedelta("1min")), checkpoint
        )

    def test_initial_timestamp_from_with_both_candle_date_from_and_candle_cache(self):
        self.candle.date_from = self.one_day_from_now.date()
        for i in range(2):
            self.create_candle_cache(self.timestamp_from + pd.Timedelta(f"{i}d"))
        timestamp_from, timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now
        )
        self.assertEqual(timestamp_from, self.two_days_from_now)
        self.assertEqual(timestamp_to, self.three_days_from_now)

    def test_initial_timestamp_from_with_both_candle_date_from_candle_cache_and_retry(
        self,
    ):
        self.candle.date_from = self.one_day_from_now.date()
        for i in range(3):
            self.create_candle_cache(self.timestamp_from + pd.Timedelta(f"{i}d"))
        timestamp_from, timestamp_to, _ = self.candle.initialize(
            self.timestamp_from, self.three_days_from_now, retry=True
        )
        self.assertEqual(timestamp_from, self.one_day_from_now)
        self.assertEqual(timestamp_to, self.three_days_from_now)


@time_machine.travel(datetime(2009, 1, 4, tzinfo=UTC), tick=False)
@patch(
    "quant_tick.models.candles.get_current_time",
    return_value=datetime(2009, 1, 4, 3, tzinfo=UTC),
)
class CandleTransactionTest(BaseHourIteratorTest, BaseTradeDataCandleTest, TestCase):
    def get_candle(self) -> ConstantCandle:
        return ConstantCandle.objects.create(
            symbol=self.symbol,
            json_data={
                "source_data": FileData.RAW,
                "sample_type": SampleType.NOTIONAL,
                "target_value": 1,
            },
        )

    def test_cache_is_rolled_back_when_data_write_fails(self, mock_get_current_time):
        filtered = self.get_filtered(self.timestamp_from, notional=Decimal(1))
        self.write_trade_data(
            self.timestamp_from,
            self.one_hour_from_now,
            filtered,
        )

        with (
            patch.object(
                self.candle,
                "write_data",
                side_effect=RuntimeError("boom"),
            ),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            self.candle.candles(self.timestamp_from, self.one_hour_from_now)

        self.assertFalse(CandleCache.objects.exists())
        self.assertFalse(CandleData.objects.exists())

    def test_lease_loss_stops_before_next_partition_commit(self, mock_get_current_time):
        first = self.get_filtered(self.timestamp_from, notional=Decimal(1))
        second = self.get_filtered(self.one_hour_from_now, notional=Decimal(1))
        self.write_trade_data(
            self.timestamp_from,
            self.one_hour_from_now,
            first,
        )
        self.write_trade_data(
            self.one_hour_from_now,
            self.two_hours_from_now,
            second,
        )

        def assert_lease_owned():
            if CandleCache.objects.exists():
                raise TaskLeaseLost("lease ownership lost")

        with self.assertRaisesRegex(TaskLeaseLost, "ownership lost"):
            self.candle.candles(
                self.timestamp_from,
                self.two_hours_from_now,
                assert_lease_owned=assert_lease_owned,
            )

        self.assertEqual(CandleCache.objects.count(), 1)
        candle_data = CandleData.objects.all()
        self.assertEqual(candle_data.count(), 1)
        self.assertEqual(candle_data[0].timestamp, self.timestamp_from)
