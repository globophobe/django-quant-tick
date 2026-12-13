from datetime import timedelta
from decimal import Decimal
from unittest.mock import call, patch

import httpx2
import pandas as pd
from django.test import TestCase

from quant_tick.constants import RETRY_INDETERMINATE, Exchange, FileData, SymbolType
from quant_tick.exchanges.api import api
from quant_tick.exchanges.deribit.controllers import DeribitTrades
from quant_tick.exchanges.phoenix.controllers import PhoenixTrades
from quant_tick.lib import aggregate_candle
from quant_tick.models import CandleData, TimeBasedCandle, TradeData
from quant_tick.storage import convert_trade_data

from ..base import BaseWriteTradeDataTest

START = pd.Timestamp("2026-01-05T00:00Z")
MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


class TradeRetryTest(BaseWriteTradeDataTest, TestCase):
    def setUp(self):
        super().setUp()
        self.symbol = self.get_symbol(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        self.candles = self.enterContext(patch("quant_tick.exchanges.api.candles_api"))
        self.enterContext(
            patch.object(
                PhoenixTrades,
                "get_candles",
                side_effect=AssertionError("unexpected full retry"),
            )
        )
        self.fetch = self.enterContext(
            patch.object(PhoenixTrades, "fetch_rest_data_frame")
        )

    def trades(self, *minutes):
        return pd.DataFrame(
            [
                self.get_random_trade(
                    timestamp=START + i * MINUTE,
                    price=Decimal(100 + i),
                    notional=Decimal(1),
                    tick_rule=1,
                )
                for i in minutes
            ]
        )

    def reference(self, *minutes, span=HOUR):
        index = pd.date_range(START, periods=span // MINUTE, freq="min")
        reference = pd.DataFrame({"notional": Decimal(0), "trades": 0}, index=index)
        for minute in minutes:
            reference.loc[START + minute * MINUTE, "notional"] += Decimal(1)
            reference.loc[START + minute * MINUTE, "trades"] += 1
        return reference

    def store(self, frame, span=HOUR, *, candles=None, symbol=None):
        return TradeData.write(
            symbol or self.symbol,
            START,
            START + span,
            self.reference(span=span) if candles is None else candles,
            raw_trades=frame,
        )[0]

    def test_corrected_reference_only_changes_verdict(self):
        original = self.store(self.trades(0, 5, 59))
        self.assertIs(original.ok, False)
        before = TradeData.objects.values().get()
        self.candles.return_value = self.reference(0, 5, 59)
        with patch("quant_tick.models.Candle.invalidate_from") as invalidate:
            api(self.symbol, START, START + HOUR, retry=True)
        self.assertEqual(TradeData.objects.values().get(), before | {"ok": True})
        self.candles.assert_called_once()
        invalidate.assert_not_called()
        self.fetch.assert_not_called()

    def test_daily_retry_fetches_only_failed_ranges_and_preserves_ties(self):
        frame = self.trades(0, 5, 5, 7, 1439)
        frame.loc[1:2, "nanoseconds"] = 876
        frame.loc[2, "price"] = frame.loc[2, "volume"] = Decimal(999)
        original = self.store(frame, DAY)
        before = original.get_data_frame(FileData.RAW)
        self.candles.return_value = self.reference(
            0, 5, 5, 7, 7, 8, 1300, 1439, span=DAY
        )
        self.fetch.side_effect = [self.trades(7, 7, 8), self.trades(1300)]
        with self.captureOnCommitCallbacks(execute=True):
            api(self.symbol, START, START + DAY, retry=True)
        self.assertEqual(
            self.fetch.call_args_list,
            [
                call(START + 7 * MINUTE, START + 9 * MINUTE),
                call(START + 1300 * MINUTE, START + 1301 * MINUTE),
            ],
        )
        self.candles.assert_called_once()
        saved = TradeData.objects.get()
        self.assertTrue(saved.ok)
        self.assertEqual((saved.frequency, saved.uid), (1440, original.uid))
        self.assertEqual(saved.json_data["candle"]["ticks"], 8)
        after = saved.get_data_frame(FileData.RAW)
        self.assertEqual(
            after.price.tolist(), [100, 105, 999, 107, 107, 108, 1400, 1539]
        )
        pd.testing.assert_frame_equal(before.iloc[:3], after.iloc[:3])
        self.assertFalse(original.raw_data.storage.exists(original.raw_data.name))

    def test_only_indeterminate_retry_reopens_unknown_and_uses_new_first_id(self):
        saved = self.store(self.trades(10), candles=pd.DataFrame())
        self.assertIsNone(saved.ok)
        self.candles.return_value = self.reference(1, 10)
        self.fetch.return_value = self.trades(1)
        for retry in (False, True):
            api(self.symbol, START, START + HOUR, retry=retry)
        self.candles.assert_not_called()
        api(self.symbol, START, START + HOUR, retry=RETRY_INDETERMINATE)
        self.fetch.assert_called_once_with(START + MINUTE, START + 2 * MINUTE)
        self.assertEqual(
            TradeData.objects.get().uid, self.fetch.return_value.uid.iloc[0]
        )

    def test_compacted_day_keeps_reusable_summary_and_invalidates_old_candles(self):
        end = START + DAY
        reference = self.reference(0, 900, 900, 1439, span=DAY)
        frame = self.trades(0, 900, 1439)
        for hour in range(24):
            start = START + hour * HOUR
            TradeData.write(
                self.symbol, start, start + HOUR, reference, raw_trades=frame
            )
        convert_trade_data(self.symbol, TradeData.objects.all(), START, end)
        original = TradeData.objects.get()
        self.assertFalse(original.ok)
        candle = TimeBasedCandle.objects.create(
            symbol=self.symbol,
            json_data={
                "window": "1d",
                "source_data": FileData.RAW,
                "min_volume_exponent": 1,
                "min_notional_exponent": 1,
            },
        )
        candle.candles(START, end)
        self.assertEqual(CandleData.objects.get(candle=candle).ticks, 3)

        self.candles.return_value = reference
        self.fetch.return_value = self.trades(900, 900)
        api(self.symbol, START, end, retry=True)
        self.fetch.assert_called_once_with(START + 900 * MINUTE, START + 901 * MINUTE)
        self.assertFalse(CandleData.objects.filter(candle=candle).exists())
        saved = TradeData.objects.get()
        self.assertTrue(saved.ok)
        expected = aggregate_candle(
            self.trades(0, 900, 900, 1439),
            min_volume_exponent=1,
            min_notional_exponent=1,
        )
        self.assertEqual(saved.json_data["candle"], expected)
        candle.candles(START, end)
        self.assertEqual(CandleData.objects.get(candle=candle).ticks, 4)

    def test_incomplete_or_interrupted_repair_keeps_original(self):
        saved = self.store(self.trades(0, 1, 2))
        self.candles.return_value = self.reference(0, 0, 1, 2, 2)
        for failure in (pd.DataFrame(), self.trades(2), RuntimeError("fetch failed")):
            self.fetch.side_effect = [self.trades(0, 0), failure]
            with self.captureOnCommitCallbacks(execute=True):
                if isinstance(failure, RuntimeError):
                    with self.assertRaisesRegex(RuntimeError, "fetch failed"):
                        api(self.symbol, START, START + HOUR, retry=True)
                else:
                    api(self.symbol, START, START + HOUR, retry=True)
            current = TradeData.objects.get()
            self.assertEqual(current.pk, saved.pk)
            self.assertFalse(current.ok)
            self.assertEqual(len(current.get_data_frame(FileData.RAW)), 3)

    def test_bitfinex_requests_only_the_bad_minute_with_inclusive_bounds(self):
        symbol = self.get_symbol(exchange=Exchange.BITFINEX, api_symbol="tBTCUSD")
        self.store(self.trades(1), symbol=symbol)
        self.candles.return_value = (
            self.reference(1, 2).iloc[1:3].drop(columns="trades")
        )
        lower = int((START + 2 * MINUTE).timestamp() * 1000)
        with (
            patch("quant_tick.exchanges.bitfinex.trades.MIN_ELAPSED_PER_REQUEST", 0),
            patch(
                "quant_tick.exchanges.bitfinex.api.httpx2.get",
                return_value=httpx2.Response(200, json=[[32, lower, 1, 102]]),
            ) as fetch,
        ):
            api(symbol, START, START + HOUR, retry=True)
        fetch.assert_called_once()
        query = httpx2.URL(fetch.call_args.args[0]).params
        self.assertEqual(
            (query["start"], query["end"], query["sort"]),
            (str(lower), str(lower + 59999), "-1"),
        )
        saved = TradeData.objects.get()
        self.assertTrue(saved.ok)
        self.assertEqual(saved.get_data_frame(FileData.RAW).price.tolist(), [101, 102])

    def test_deribit_replaces_the_same_minutes_in_all_enabled_files(self):
        symbol = self.get_symbol(
            exchange=Exchange.DERIBIT,
            api_symbol="BTC-PERPETUAL",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=True,
            save_aggregated=True,
            significant_trade_filter=1000,
        )
        self.store(self.trades(0, 2, 59), symbol=symbol)
        self.candles.return_value = self.reference(0, 2, 2, 59)
        with patch.object(
            DeribitTrades, "fetch_rest_data_frame", return_value=self.trades(2, 2)
        ) as fetch:
            api(symbol, START, START + HOUR, retry=True)
        fetch.assert_called_once_with(START + 2 * MINUTE, START + 3 * MINUTE)
        saved = TradeData.objects.get()
        self.assertTrue(saved.ok)
        self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 4)
        self.assertEqual(
            saved.get_data_frame(FileData.AGGREGATED).ticks.tolist(), [1, 2, 1]
        )
        self.assertEqual(
            saved.get_data_frame(FileData.FILTERED).totalTicks.tolist(), [1, 2, 1]
        )

    def test_id_based_collector_revalidates_before_falling_back(self):
        symbol = self.get_symbol(exchange=Exchange.COINBASE, api_symbol="BTC-USD")
        saved = self.store(self.trades(1, 2), symbol=symbol)
        with patch("quant_tick.exchanges.api.coinbase_trades") as collect:
            self.candles.return_value = self.reference(1, 2, 3)
            api(symbol, START, START + HOUR, retry=True)
            collect.assert_called_once()
            self.assertTrue(collect.call_args.kwargs["retry"])
            self.candles.return_value = self.reference(1, 2)
            api(symbol, START, START + HOUR, retry=True)
            collect.assert_called_once()
        saved.refresh_from_db()
        self.assertTrue(saved.ok)

    def test_surrounding_gaps_and_partial_requests_use_regular_collector(self):
        self.store(self.trades(10))
        self.candles.return_value = self.reference(10)
        with patch("quant_tick.exchanges.api.phoenix_trades") as collect:
            api(self.symbol, START + MINUTE, START + HOUR, retry=True)
            self.candles.assert_not_called()
            api(self.symbol, START - MINUTE, START + HOUR + MINUTE, retry=True)
        self.assertEqual(
            [
                (c.kwargs["timestamp_from"], c.kwargs["timestamp_to"])
                for c in collect.call_args_list
            ],
            [
                (START + MINUTE, START + HOUR),
                (START + HOUR, START + HOUR + MINUTE),
                (START - MINUTE, START),
            ],
        )
        self.assertTrue(TradeData.objects.get().ok)

    def test_recheck_under_lock_rejects_concurrent_change(self):
        saved = self.store(self.trades(0))
        self.candles.return_value = self.reference(0, 1)

        def change_source(*args):
            TradeData.objects.filter(pk=saved.pk).update(ok=True)
            return self.trades(1)

        self.fetch.side_effect = change_source
        with self.assertRaisesRegex(RuntimeError, "changed during retry"):
            api(self.symbol, START, START + HOUR, retry=True)
        self.assertEqual(TradeData.objects.get().pk, saved.pk)
        self.assertTrue(TradeData.objects.get().ok)

    def test_status_change_is_lease_guarded(self):
        saved = self.store(self.trades(0))
        self.candles.return_value = self.reference(0)

        def lost():
            raise RuntimeError("lost lease")

        with self.assertRaisesRegex(RuntimeError, "lost lease"):
            api(self.symbol, START, START + HOUR, retry=True, assert_lease_owned=lost)
        saved.refresh_from_db()
        self.assertFalse(saved.ok)

    def test_empty_partition_recovers_a_newly_reported_trade(self):
        self.store(pd.DataFrame(), candles=self.reference(30))
        self.candles.return_value = self.reference(30)
        self.fetch.return_value = self.trades(30)
        api(self.symbol, START, START + HOUR, retry=True)
        self.fetch.assert_called_once_with(START + 30 * MINUTE, START + 31 * MINUTE)
        saved = TradeData.objects.get()
        self.assertTrue(saved.ok)
        self.assertEqual(saved.uid, self.fetch.return_value.uid.iloc[0])

    def test_empty_phoenix_reply_needs_an_explicit_zero_count(self):
        saved = self.store(self.trades(0))
        self.fetch.return_value = pd.DataFrame()
        self.candles.return_value = self.reference().drop(columns="trades")
        api(self.symbol, START, START + HOUR, retry=True)
        self.assertEqual(TradeData.objects.get().pk, saved.pk)
        self.candles.return_value = self.reference()
        api(self.symbol, START, START + HOUR, retry=True)
        current = TradeData.objects.get()
        self.assertTrue(current.ok)
        self.assertFalse(current.raw_data)
        self.assertEqual(current.uid, "")

    def test_write_failure_rolls_back_invalidation_and_preserves_original(self):
        saved = self.store(self.trades(0, 1))
        self.candles.return_value = self.reference(0, 1, 1)
        self.fetch.return_value = self.trades(1, 1)
        with (
            self.captureOnCommitCallbacks(execute=True),
            patch("quant_tick.models.Candle.invalidate_from") as invalidate,
            patch.object(
                TradeData, "prepare_data", side_effect=OSError("storage failed")
            ),
            self.assertRaisesRegex(OSError, "storage failed"),
        ):
            api(self.symbol, START, START + HOUR, retry=True)
        invalidate.assert_called_once_with(self.symbol, START, START + HOUR)
        self.assertEqual(TradeData.objects.get().pk, saved.pk)
        self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 2)
