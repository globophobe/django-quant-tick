from datetime import timedelta
from decimal import Decimal
from itertools import product
from unittest.mock import call, patch

import httpx2
import pandas as pd
import sentry_sdk
import time_machine
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase
from sentry_sdk.integrations.logging import LoggingIntegration
from tasks import get_workflow

from quant_tick.constants import (
    RETRY_INDETERMINATE,
    Exchange,
    FileData,
    Frequency,
    SymbolType,
)
from quant_tick.controllers.rest import TradePaginator
from quant_tick.exchanges.api import RETRY_ARCHIVES, RETRY_READERS, api
from quant_tick.exchanges.binance.controllers import BinanceTradesREST, BinanceTradesS3
from quant_tick.exchanges.binance_futures.controllers import (
    BinanceFuturesTradesREST,
    BinanceFuturesTradesS3,
)
from quant_tick.exchanges.bitfinex.controllers import BitfinexTrades
from quant_tick.exchanges.bybit.controllers import (
    BybitSpotTradesS3,
    BybitTradesWebSocket,
)
from quant_tick.exchanges.coinbase.controllers import CoinbaseTrades
from quant_tick.exchanges.deribit.controllers import DeribitTrades
from quant_tick.exchanges.hyperliquid.controllers import HyperliquidTradesWebSocket
from quant_tick.exchanges.phoenix.controllers import PhoenixTrades
from quant_tick.lib import aggregate_candle
from quant_tick.models import (
    Candle,
    CandleData,
    TaskState,
    TimeBasedCandle,
    TradeData,
    WebSocketData,
)
from quant_tick.services.trade_coverage import TradeWritePlan
from quant_tick.services.trade_retries import DailyReplacement
from quant_tick.storage import convert_trade_data

from ..base import BaseWriteTradeDataTest
from .base import FileTransactionTestCase

START = pd.Timestamp("2026-01-05T00:00Z")
MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


class TradeCommitTest(BaseWriteTradeDataTest, FileTransactionTestCase):
    def setUp(self):
        super().setUp()
        self.symbol = self.get_symbol(
            exchange=Exchange.BINANCE, save_aggregated=True, significant_trade_filter=1
        )
        self.original = self.write(1)[0]
        self.plan = TradeWritePlan(self.symbol)
        self.plan.include(self.original)

    def write(self, quantity, **kwargs):
        raw = self.get_raw(
            START, price=Decimal(100), notional=Decimal(quantity), tick_rule=1
        )
        return TradeData.write(
            self.symbol,
            START,
            START + MINUTE,
            raw[["timestamp", "notional"]].set_index("timestamp"),
            raw_trades=raw,
            protect_empty=True,
            **kwargs,
        )

    def assert_replacement_readable(self):
        saved = TradeData.objects.get(symbol=self.symbol)
        self.assertNotEqual(saved.pk, self.original.pk)
        for field in FileData:
            with self.subTest(field=field):
                self.assertEqual(saved.get_data_frame(field).notional.tolist(), [2])

    def test_partition_survives_lost_commit_reply(self):
        with self.lost_commit_reply():
            self.write(2, plan=self.plan)
        self.assert_replacement_readable()

    def test_staged_retry_survives_lost_commit_reply(self):
        replacement = DailyReplacement(self.plan, None, None)
        self.write(2, stage=replacement.stage)
        with self.lost_commit_reply():
            replacement.commit(set())
        self.assert_replacement_readable()

    def test_staged_retry_discards_uploads_on_lost_lease_before_commit(self):
        def check_lease():
            if TradeData.objects.exclude(pk=self.original.pk).exists():
                raise RuntimeError("lost lease after insert")

        replacement = DailyReplacement(self.plan, None, check_lease)
        self.write(2, stage=replacement.stage)
        staged = replacement.pending[START]
        with self.assertRaisesRegex(RuntimeError, "lost lease after insert"):
            replacement.commit(set())
        self.assertEqual(TradeData.objects.get(symbol=self.symbol), self.original)
        for field in FileData:
            upload = getattr(staged, field)
            self.assertFalse(upload.storage.exists(upload.name))
            self.assertEqual(self.original.get_data_frame(field).notional.tolist(), [1])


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

    def test_malformed_trade_responses_never_replace_saved_history(self):
        for exchange, controller, payload in (
            (Exchange.COINBASE, CoinbaseTrades, {}),
            (Exchange.BITFINEX, BitfinexTrades, {}),
            (Exchange.DERIBIT, DeribitTrades, {"result": {}}),
            (Exchange.DERIBIT, DeribitTrades, {"result": {"trades": []}}),
            (
                Exchange.DERIBIT,
                DeribitTrades,
                {"result": {"trades": {}, "has_more": False}},
            ),
            (
                Exchange.DERIBIT,
                DeribitTrades,
                {"result": {"trades": [], "has_more": 0}},
            ),
        ):
            with self.subTest(exchange=exchange, payload=payload):
                symbol = self.get_symbol(exchange=exchange)
                symbol.date_from = START.date()
                original = self.store(self.trades(0), MINUTE, symbol=symbol)
                response = httpx2.Response(
                    200,
                    json=payload,
                    request=httpx2.Request("GET", "https://example.test/trades"),
                )
                with (
                    patch.object(
                        controller,
                        "get_candles",
                        return_value=self.reference(0, 0, span=MINUTE),
                    ),
                    patch("httpx2.get", return_value=response),
                    self.assertRaisesRegex(TypeError, "page"),
                ):
                    api(symbol, START, START + MINUTE, retry=True)
                self.assertEqual(TradeData.objects.get(symbol=symbol), original)

    def test_empty_rest_retry_never_removes_saved_trades(self):
        symbol = self.get_symbol()
        original = self.store(self.trades(0), MINUTE, symbol=symbol)
        response = httpx2.Response(
            200, json=[], request=httpx2.Request("GET", "https://example.test/trades")
        )
        with (
            patch.object(CoinbaseTrades, "get_candles") as candles,
            patch("httpx2.get", return_value=response),
        ):
            for reference in (
                self.reference(0, 0, span=MINUTE),
                pd.DataFrame(),
                self.reference(span=MINUTE),
            ):
                candles.return_value = reference
                with self.assertLogs("quant_tick", level="ERROR") as reports:
                    api(symbol, START, START + MINUTE, retry=True)
                self.assertEqual(len(reports.records), 1)
                self.assertEqual(TradeData.objects.get(symbol=symbol), original)

    def test_missing_fills_reach_sentry_once_and_do_not_block_gap_collection(self):
        symbol = self.get_symbol(exchange=Exchange.COINBASE, api_symbol="BTC-USD")
        first, second, quiet = TradeData.write(
            symbol,
            START,
            START + 3 * MINUTE,
            self.reference(2),
            raw_trades=self.trades(0, 1),
        )
        page = [
            {
                "trade_id": 3,
                "time": (START + 3 * MINUTE).isoformat(),
                "price": "102",
                "size": "1",
                "side": "sell",
            }
        ]
        events = []
        with (
            self.assertLogs("quant_tick", level="ERROR"),
            sentry_sdk.init(
                dsn="https://public@example.invalid/1",
                transport=events.append,
                default_integrations=False,
                integrations=[LoggingIntegration(level=None)],
            ),
            patch.object(CoinbaseTrades, "get_candles", return_value=self.reference(3)),
            patch.object(CoinbaseTrades, "iter_api", return_value=(page, True, None)),
            patch.object(
                first.raw_data.storage, "open", side_effect=AssertionError("file read")
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            api(symbol, START, START + HOUR, retry=RETRY_INDETERMINATE)
        saved = list(TradeData.objects.filter(symbol=symbol))
        self.assertEqual(saved[:2], [first, second])
        self.assertEqual(len(saved), 60)
        self.assertTrue(all(row.ok for row in saved[2:]))
        self.assertNotEqual(saved[2], quiet)
        self.assertIsNone(saved[2].json_data)
        self.assertEqual(saved[3].get_data_frame(FileData.RAW).price.tolist(), [102])
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["level"], "error")
        self.assertIn("coinbase BTC-USD", event["logentry"]["formatted"])
        self.assertEqual(event["extra"]["affected_minutes"], 2)
        self.assertEqual(event["extra"]["example_minute"], START.isoformat())

    def test_daily_archives_must_cover_the_requested_date_before_replacing_history(
        self,
    ):
        for exchange, controller in (
            (Exchange.BINANCE, BinanceTradesS3),
            (Exchange.BYBIT, BybitSpotTradesS3),
        ):
            symbol = self.get_symbol(exchange=exchange)
            original = self.store(self.trades(0), symbol=symbol)
            self.candles.return_value = self.reference(0, 0)
            with (
                patch.object(
                    controller, "get_candles", return_value=self.candles.return_value
                ),
                patch.object(controller, "get_data_frame_chunks") as download,
            ):
                for offset in (DAY, HOUR, None):
                    with self.subTest(exchange=exchange, offset=offset):
                        at = START + (offset or HOUR)
                        row = (
                            {
                                "id": 42,
                                "time": at.value // 1000,
                                "qty": "1.0",
                                "isBuyerMaker": False,
                                "price": "321.1",
                            }
                            if exchange == Exchange.BINANCE
                            else {
                                "id": "42",
                                "timestamp": str(at.value // 1_000_000),
                                "price": "321.1",
                                "volume": "1.0",
                                "side": "buy",
                            }
                        )
                        download.return_value = iter(
                            [pd.DataFrame([row])] if offset else []
                        )
                        if offset == DAY:
                            first = row | (
                                {"time": START.value // 1000}
                                if exchange == Exchange.BINANCE
                                else {"timestamp": str(START.value // 1_000_000)}
                            )
                            download.return_value = iter(
                                [pd.DataFrame([first]), pd.DataFrame([row])]
                            )
                            with (
                                self.captureOnCommitCallbacks(execute=True),
                                self.assertRaisesRegex(ValueError, "archive"),
                            ):
                                api(symbol, START, START + HOUR, retry=True)
                            self.assertTrue(
                                original.raw_data.storage.exists(original.raw_data.name)
                            )
                        elif offset == HOUR:
                            with self.assertLogs(
                                "quant_tick", level="ERROR"
                            ) as reports:
                                api(symbol, START, START + HOUR, retry=True)
                            self.assertEqual(reports.records[0].affected_minutes, 1)
                        else:
                            with self.assertNoLogs("quant_tick", level="ERROR"):
                                api(symbol, START, START + HOUR, retry=True)
                        self.assertEqual(TradeData.objects.get(symbol=symbol), original)

    @time_machine.travel(START + 12 * MINUTE, tick=False)
    def test_ordinary_websocket_collection_keeps_saved_minutes(self):
        for exchange, controller in (
            (Exchange.HYPERLIQUID, HyperliquidTradesWebSocket),
            (Exchange.BYBIT, BybitTradesWebSocket),
        ):
            for verdict in (False, None):
                with self.subTest(exchange=exchange, verdict=verdict):
                    symbol = self.get_symbol(
                        exchange=exchange, api_symbol=f"BTC{verdict}"
                    )
                    original = self.store(
                        self.trades(0, 0, 0),
                        MINUTE,
                        candles=pd.DataFrame()
                        if verdict is None
                        else self.reference(0, span=MINUTE),
                        symbol=symbol,
                    )
                    self.assertIs(original.ok, verdict)
                    WebSocketData.objects.create(
                        exchange=exchange,
                        api_symbol=symbol.api_symbol,
                        timestamp=START,
                        raw_trades=[
                            {
                                "uid": "1",
                                "timestamp": START.isoformat(),
                                "nanoseconds": 0,
                                "price": "100",
                                "volume": "100",
                                "notional": "1",
                                "tickRule": 1,
                            }
                        ],
                    )
                    with (
                        patch.object(
                            controller,
                            "get_candles",
                            return_value=self.reference(0, span=MINUTE),
                        ) as fetch,
                        patch.object(
                            BybitSpotTradesS3,
                            "get_data_frame_chunks",
                            return_value=None,
                        ),
                    ):
                        api(symbol, START, START + MINUTE)
                    fetch.assert_not_called()
                    saved = TradeData.objects.get(symbol=symbol)
                    self.assertEqual(saved, original)
                    self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 3)

    @time_machine.travel(START + MINUTE, tick=False)
    def test_aggregate_only_websocket_cannot_displace_raw_on_retry_or_fallback(self):
        symbol = self.get_symbol(exchange=Exchange.BYBIT, save_aggregated=True)
        ref = self.reference(0, span=MINUTE)
        original = self.store(self.trades(0, 0), MINUTE, candles=ref, symbol=symbol)
        WebSocketData.objects.create(
            exchange=symbol.exchange,
            api_symbol=symbol.api_symbol,
            timestamp=START,
            aggregated_trades=[
                {
                    "uid": "1",
                    "timestamp": START.isoformat(),
                    "nanoseconds": 0,
                    "price": "100",
                    "notional": "1",
                    "volume": "100",
                    "tickRule": 1,
                    "ticks": 1,
                }
            ],
        )
        archive = pd.DataFrame(
            [
                {
                    "id": "2",
                    "timestamp": str(START.value // 1_000_000),
                    "price": "100",
                    "volume": "1",
                    "side": "buy",
                }
            ]
        )
        with (
            patch.object(BybitTradesWebSocket, "get_candles", return_value=ref),
            patch.object(BybitSpotTradesS3, "get_candles", return_value=ref),
            patch.object(
                BybitSpotTradesS3,
                "get_data_frame_chunks",
                side_effect=[None, [archive]],
            ) as download,
        ):
            api(symbol, START, START + MINUTE, retry=RETRY_INDETERMINATE)
            self.assertEqual(TradeData.objects.get(symbol=symbol), original)
            api(symbol, START, START + MINUTE, retry=RETRY_INDETERMINATE)
        self.assertEqual(download.call_count, 2)
        saved = TradeData.objects.get(symbol=symbol)
        self.assertTrue(saved.ok)
        self.assertEqual(saved.uid, "2")
        for field in symbol.trade_data_fields:
            self.assertEqual(len(saved.get_data_frame(field)), 1)

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_full_hour_bybit_retry_protects_individual_minutes(self):
        symbol = self.get_symbol(exchange=Exchange.BYBIT)
        first, second = TradeData.write(
            symbol,
            START,
            START + 2 * MINUTE,
            self.reference(0, 0, 1, 1),
            raw_trades=self.trades(0, 1),
        )
        archive = pd.DataFrame(
            [
                {
                    "id": "2",
                    "timestamp": str(START.value // 1_000_000),
                    "price": "100",
                    "volume": "1",
                    "side": "buy",
                }
            ]
        )
        with (
            patch.object(
                BybitSpotTradesS3, "get_data_frame_chunks", return_value=[archive]
            ),
            patch.object(
                BybitSpotTradesS3, "get_candles", return_value=self.reference(0, 1)
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            api(symbol, START, START + HOUR, retry=True)
        saved = list(TradeData.objects.filter(symbol=symbol))
        self.assertEqual(len(saved), 60)
        self.assertTrue(saved[0].ok)
        self.assertNotEqual(saved[0], first)
        self.assertEqual(saved[1], second)
        self.assertEqual(saved[1].get_data_frame(FileData.RAW).price.tolist(), [101])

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

    def _binance_day_with_stale_last_hour(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE, api_symbol="BNBBTC")
        minutes = list(range(0, 23 * 60, 60))
        reference = self.reference(*minutes, span=DAY)
        self.candles.return_value = reference
        original = self.store(
            self.trades(*minutes, 23 * 60), DAY, candles=reference, symbol=symbol
        )
        end = START + DAY
        candle = TimeBasedCandle.objects.create(
            symbol=symbol, json_data={"window": "1h", "source_data": FileData.RAW}
        )
        candle.candles(START, end)
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 24)
        rows = [self._binance_row(i, i + 1, archive=False) for i in reversed(range(23))]

        def hourly(lower, upper):
            return reference.loc[lower : upper - MINUTE]

        self.enterContext(
            patch.object(BinanceTradesS3, "get_data_frame_chunks", return_value=None)
        )
        pages = self.enterContext(
            patch.object(BinanceTradesREST, "iter_api", return_value=(rows, True, None))
        )
        self.enterContext(
            patch.object(BinanceTradesREST, "get_candles", side_effect=hourly)
        )
        return original, candle, pages

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_daily_binance_retry_keeps_populated_minutes_despite_zero_candles(self):
        original, candle, _ = self._binance_day_with_stale_last_hour()
        symbol, end = original.symbol, START + DAY
        api(symbol, end - HOUR, end, retry=True)
        self.assertEqual(TradeData.objects.get(symbol=symbol), original)
        with (
            self.captureOnCommitCallbacks(execute=True),
            self.assertLogs("quant_tick", level="ERROR") as reports,
        ):
            api(symbol, START, end, retry=True)
        self.assertEqual(len(reports.records), 1)
        self.assertEqual(reports.records[0].example_minute, (end - HOUR).isoformat())
        self.assertTrue(original.raw_data.storage.exists(original.raw_data.name))
        saved = TradeData.objects.get(symbol=symbol)
        self.assertEqual(saved, original)
        self.assertFalse(saved.ok)
        self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 24)
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 24)

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_summary_only_day_survives_empty_retry_without_guessing_a_minute(self):
        symbol = self.get_symbol(
            exchange=Exchange.PHOENIX, symbol_type=SymbolType.PERPETUAL, save_raw=False
        )
        original = self.store(
            self.trades(15), DAY, candles=self.reference(span=DAY), symbol=symbol
        )
        self.fetch.return_value = pd.DataFrame()
        with (
            self.assertNoLogs("quant_tick", level="ERROR"),
            patch.object(
                PhoenixTrades, "get_candles", return_value=self.reference(span=DAY)
            ),
        ):
            api(symbol, START, START + DAY, retry=True)
        self.assertEqual(self.fetch.call_count, 24)
        self.assertEqual(TradeData.objects.get(symbol=symbol), original)

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_failed_full_day_retry_preserves_original_files_and_candles(self):
        original, candle, pages = self._binance_day_with_stale_last_hour()
        end = START + DAY
        storage = original.raw_data.storage

        def assert_preserved():
            self.assertEqual(TradeData.objects.get(symbol=original.symbol), original)
            self.assertTrue(storage.exists(original.raw_data.name))
            self.assertEqual(CandleData.objects.filter(candle=candle).count(), 24)

        pages.side_effect = RuntimeError("download interrupted")
        with self.assertRaisesRegex(RuntimeError, "download interrupted"):
            api(original.symbol, START, end, retry=True)
        assert_preserved()

        pages.side_effect = None
        complete = self.candles.return_value
        self.candles.return_value = complete.iloc[:-1]
        with self.assertLogs("quant_tick.services.trade_retries", level="WARNING"):
            api(original.symbol, START, end, retry=True)
        assert_preserved()

        self.candles.return_value = self.reference(*range(0, 1440, 60), 1380, span=DAY)
        pages.return_value = (
            [self._binance_row(23, uid, archive=False) for uid in (25, 24)],
            True,
            None,
        )
        with (
            self.captureOnCommitCallbacks(execute=True),
            patch.object(storage, "save", side_effect=OSError("upload failed")),
            self.assertRaisesRegex(OSError, "upload failed"),
        ):
            api(original.symbol, START, end, retry=True)
        assert_preserved()

    @staticmethod
    def _binance_row(hour, uid, *, archive=True, minute=0, futures=False):
        time = (START + hour * HOUR + minute * MINUTE).value
        if futures:
            ms = time // 1_000_000
            if archive:
                return {
                    "agg_trade_id": uid,
                    "price": "100",
                    "quantity": "1",
                    "first_trade_id": uid,
                    "last_trade_id": uid,
                    "transact_time": ms,
                    "is_buyer_maker": False,
                }
            return {
                "a": uid,
                "p": "100",
                "q": "1",
                "f": uid,
                "l": uid,
                "T": ms,
                "m": False,
            }
        return {
            "id": uid,
            "time": time // (1000 if archive else 1_000_000),
            "price": "100",
            "qty": "1",
            "isBuyerMaker": False,
        }

    def archive_symbol(self, exchange):
        futures = exchange == Exchange.BINANCE_FUTURES
        return self.get_symbol(
            exchange=exchange,
            api_symbol="BTCUSD" if exchange == Exchange.BYBIT_INVERSE else "BTCUSDT",
            symbol_type=SymbolType.SPOT
            if exchange in (Exchange.BINANCE, Exchange.BYBIT)
            else SymbolType.PERPETUAL,
            save_raw=not futures,
            save_aggregated=futures,
        )

    def archive_row(self, symbol, minute):
        target = START + minute * MINUTE
        if symbol.exchange == Exchange.BYBIT:
            return {
                "id": str(minute + 1),
                "price": "100",
                "volume": "1",
                "side": "buy",
                "timestamp": str(target.value // 1_000_000),
            }
        if symbol.exchange in (Exchange.BYBIT_LINEAR, Exchange.BYBIT_INVERSE):
            return {
                "timestamp": str(target.value // 1_000_000_000),
                "symbol": symbol.api_symbol,
                "price": "100",
                "size": "100" if symbol.exchange == Exchange.BYBIT_INVERSE else "1",
                "side": "Buy",
                "trdMatchID": str(minute + 1),
            }
        return self._binance_row(
            minute // 60,
            minute + 1,
            minute=minute % 60,
            futures=symbol.exchange == Exchange.BINANCE_FUTURES,
        )

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_mixed_archive_day_shares_download_and_reference(self):
        for exchange, source in RETRY_ARCHIVES.items():
            with self.subTest(exchange=exchange):
                symbol = self.archive_symbol(exchange)
                # Two failed hours alternate with two gaps. The archive also
                # contains different prices for the matching minutes.
                full = self.reference(1, 34, 60, 121, 154, 180, span=4 * HOUR)
                full["volume"] = full.notional * Decimal(100)
                for i in (1, 121):
                    full.loc[START + i * MINUTE, "volume"] = Decimal(100 + i)
                    start = START + (i - 1) * MINUTE
                    (original,) = TradeData.write(
                        symbol, start, start + HOUR, full, raw_trades=self.trades(i)
                    )
                    self.assertIs(original.ok, False)
                archive = pd.DataFrame(
                    [self.archive_row(symbol, i) for i in (1, 34, 60, 121, 154, 180)]
                )
                self.candles.reset_mock()
                self.candles.return_value = full
                storage = getattr(original, symbol.trade_data_fields[0]).storage
                with (
                    patch.object(
                        source, "get_data_frame_chunks", return_value=iter([archive])
                    ) as download,
                    patch.object(
                        source,
                        "get_candles",
                        side_effect=AssertionError("duplicate candles"),
                    ),
                    patch.object(storage, "open", wraps=storage.open) as reads,
                    patch.object(storage, "save", wraps=storage.save) as writes,
                ):
                    api(symbol, START, START + 4 * HOUR, retry=True)
                download.assert_called_once_with(START.date())
                self.candles.assert_called_once_with(
                    symbol, START, START + 4 * HOUR, resolution="1m"
                )
                self.assertEqual((reads.call_count, writes.call_count), (2, 4))
                rows = list(TradeData.objects.filter(symbol=symbol))
                self.assertEqual(len(rows), 4)
                self.assertTrue(all(r.ok for r in rows))
                self.assertEqual(
                    [
                        r.get_data_frame(symbol.trade_data_fields[0]).price.tolist()
                        for r in rows
                    ],
                    [[101, 100], [100], [221, 100], [100]],
                )

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_mixed_retry_keeps_hours_verified_during_the_reference_request(self):
        for exchange, source in RETRY_ARCHIVES.items():
            with self.subTest(exchange=exchange):
                self.check_concurrent_gap_fill(exchange, source)

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_staged_binance_retry_skips_a_newly_verified_gap(self):
        for exchange in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
            with self.subTest(exchange=exchange):
                self.check_concurrent_gap_fill(exchange, RETRY_ARCHIVES[exchange])

    def check_concurrent_gap_fill(self, exchange, source):
        symbol = self.archive_symbol(exchange)
        full = self.reference(0, 34, 60, 61, span=2 * HOUR)
        full["volume"] = full.notional * Decimal(100)
        self.store(self.trades(0), candles=full, symbol=symbol)
        incoming = self.trades(60, 61).assign(price=Decimal(100), volume=Decimal(100))
        verified = []

        def fill_gap(*args, **kwargs):
            verified.extend(
                TradeData.write(
                    symbol, START + HOUR, START + 2 * HOUR, full, raw_trades=incoming
                )
            )
            self.assertIs(verified[0].ok, True)
            return full

        self.candles.side_effect = fill_gap
        # The archive can repair 00:34 but is missing the fill at 01:01.
        archive = pd.DataFrame([self.archive_row(symbol, i) for i in (34, 60)])
        with (
            patch.object(source, "get_data_frame_chunks", return_value=[archive]),
            self.captureOnCommitCallbacks(execute=True),
        ):
            api(symbol, START, START + 2 * HOUR, retry=True)
        repaired, current = TradeData.objects.filter(symbol=symbol)
        self.assertTrue(repaired.ok)
        self.assertEqual(current, verified[0])
        self.assertTrue(current.ok)
        self.assertEqual(len(current.get_data_frame(symbol.trade_data_fields[0])), 2)

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_planned_gap_skips_new_coverage_regardless_of_verdict(self):
        for retry, verdict, window, span in product(
            (False, True, RETRY_INDETERMINATE),
            (True, False, None),
            (MINUTE, HOUR),
            (MINUTE, HOUR),
        ):
            with self.subTest(retry=retry, verdict=verdict, window=window, span=span):
                self.check_new_coverage(retry, verdict, window, span)

    def check_new_coverage(self, retry, verdict, window, span):
        symbol = self.archive_symbol(Exchange.BYBIT)
        lower = START + MINUTE if window == MINUTE else START
        minutes = (1,) if window == MINUTE else (0, 2)
        archive = pd.DataFrame([self.archive_row(symbol, i) for i in minutes])
        saved = []

        def fill_before_lock():
            start = START + MINUTE if span == MINUTE else START
            candles = self.reference(1, 1) if verdict else self.reference(1)
            saved.extend(
                TradeData.write(
                    symbol,
                    start,
                    start + span,
                    pd.DataFrame() if verdict is None else candles,
                    raw_trades=self.trades(1, 1),
                )
            )

        storage = TradeData._meta.get_field(FileData.RAW).storage
        with (
            patch.object(
                BybitSpotTradesS3, "get_data_frame_chunks", return_value=[archive]
            ),
            patch.object(
                BybitSpotTradesS3, "get_candles", return_value=self.reference(0, 1, 2)
            ),
            patch.object(
                Candle, "invalidate_from", wraps=Candle.invalidate_from
            ) as invalidate,
            patch.object(storage, "open", wraps=storage.open) as reads,
            patch.object(storage, "save", wraps=storage.save) as writes,
            self.captureOnCommitCallbacks(execute=True),
        ):
            api(
                symbol,
                lower,
                lower + window,
                retry=retry,
                assert_lease_owned=fill_before_lock,
            )
        invalidate.assert_called_once()
        reads.assert_not_called()
        writes.assert_called_once()
        current = TradeData.objects.get(symbol=symbol)
        self.assertEqual(current, saved[0])
        self.assertIs(current.ok, verdict)
        self.assertEqual(
            current.get_data_frame(FileData.RAW).price.tolist(), [101, 101]
        )

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_retry_does_not_adopt_another_failed_minute_during_download(self):
        for exchange in (Exchange.BINANCE, Exchange.BYBIT):
            with self.subTest(exchange=exchange):
                symbol = self.archive_symbol(exchange)
                source = RETRY_ARCHIVES[exchange]
                original = self.store(self.trades(0), MINUTE, symbol=symbol)
                saved = []

                def download(date, symbol=symbol, saved=saved):
                    saved.append(self.store(self.trades(0, 0), MINUTE, symbol=symbol))
                    return [pd.DataFrame([self.archive_row(symbol, i) for i in (0, 1)])]

                with (
                    patch.object(source, "get_data_frame_chunks", side_effect=download),
                    patch.object(
                        source, "get_candles", return_value=self.reference(0, 1)
                    ),
                    self.captureOnCommitCallbacks(execute=True),
                ):
                    api(symbol, START, START + 2 * MINUTE, retry=True)
                current, gap = TradeData.objects.filter(symbol=symbol)
                self.assertIs(original.ok, False)
                self.assertEqual(current, saved[0])
                self.assertIs(current.ok, False)
                self.assertEqual(len(current.get_data_frame(FileData.RAW)), 2)
                self.assertTrue(gap.ok)

    @time_machine.travel(START + HOUR + 2 * MINUTE, tick=False)
    def test_workflow_retries_latest_hour_then_only_fills_older_gaps(self):
        symbol = self.archive_symbol(Exchange.BYBIT)
        market = {"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}
        workflow = get_workflow("http://testserver/", [market])
        trade_step = workflow["main"]["steps"][0]["getTradeData"]
        (request,) = trade_step["parallel"]["for"]["in"]
        reference = self.reference(0, 1, 2, 3, 4, 5, span=HOUR + 2 * MINUTE)
        old = self.store(self.trades(0, 0), MINUTE, symbol=symbol)
        # The latest hour starts at 00:02. Retained WebSocket fills are
        # available for both gaps and all three original validation states.
        for i in range(6):
            WebSocketData.objects.create(
                **market,
                timestamp=START + i * MINUTE,
                raw_trades=self.trades(i).to_dict("records"),
            )
        for i in (2, 3, 4):
            start = START + i * MINUTE
            TradeData.write(
                symbol,
                start,
                start + MINUTE,
                pd.DataFrame() if i == 3 else reference,
                raw_trades=self.trades(i, i) if i != 4 else self.trades(i),
            )
        TradeData.objects.bulk_create(
            [
                TradeData(
                    symbol=symbol,
                    timestamp=START - i * DAY,
                    frequency=Frequency.DAY,
                    ok=True,
                )
                for i in range(1, 8)
            ]
            + [
                TradeData(
                    symbol=symbol,
                    timestamp=START + i * MINUTE,
                    frequency=Frequency.MINUTE,
                    ok=True,
                )
                for i in range(6, 62)
            ]
        )
        storage = TradeData._meta.get_field(FileData.RAW).storage
        with (
            patch.object(BybitSpotTradesS3, "get_data_frame_chunks") as download,
            patch.object(BybitTradesWebSocket, "get_candles", return_value=reference),
            patch.object(storage, "open", wraps=storage.open) as reads,
            patch.object(storage, "save", wraps=storage.save) as writes,
        ):
            response = self.client.get(request["url"])
        self.assertEqual(response.json(), {"ok": True})
        download.assert_not_called()
        reads.assert_not_called()
        self.assertEqual(writes.call_count, 4)
        rows = list(TradeData.objects.filter(symbol=symbol, timestamp__gte=START)[:6])
        self.assertEqual(rows[0], old)
        self.assertEqual([row.ok for row in rows], [False] + [True] * 5)
        self.assertEqual(
            [row.get_data_frame(FileData.RAW).price.tolist() for row in rows],
            [[100, 100], [101], [102], [103], [104], [105]],
        )

    @time_machine.travel(START + 75 * MINUTE, tick=False)
    def test_rolling_retry_shares_one_archive_with_the_new_quarter_hour(self):
        for exchange, source in RETRY_ARCHIVES.items():
            with self.subTest(exchange=exchange):
                symbol = self.archive_symbol(exchange)
                full = self.reference(2, 40, 58, *range(60, 75), span=75 * MINUTE)
                full["volume"] = full.notional * Decimal(100)
                for i in (2, 58):
                    full.loc[START + i * MINUTE, "volume"] = Decimal(100 + i)
                self.store(self.trades(2, 58), candles=full, symbol=symbol)
                archive = pd.DataFrame(
                    [self.archive_row(symbol, i) for i in (2, 40, 58, *range(60, 75))]
                )
                self.candles.reset_mock()
                self.candles.return_value = full
                with (
                    patch.object(
                        source, "get_data_frame_chunks", return_value=[archive]
                    ) as download,
                    patch.object(
                        source,
                        "get_candles",
                        side_effect=AssertionError("duplicate reference"),
                    ),
                    patch.object(
                        RETRY_READERS.get(exchange, BybitTradesWebSocket),
                        "get_candles",
                        side_effect=AssertionError("duplicate reference"),
                    ),
                    self.captureOnCommitCallbacks(execute=True),
                ):
                    api(
                        symbol,
                        START + 15 * MINUTE,
                        START + 75 * MINUTE,
                        retry=RETRY_INDETERMINATE,
                    )
                download.assert_called_once_with(START.date())
                self.candles.assert_called_once_with(
                    symbol, START, START + 75 * MINUTE, resolution="1m"
                )
                repaired, *new = TradeData.objects.filter(symbol=symbol)
                self.assertTrue(repaired.ok)
                self.assertEqual(repaired.frequency, Frequency.HOUR)
                self.assertEqual(
                    repaired.get_data_frame(symbol.trade_data_fields[0]).price.tolist(),
                    [102, 100, 158],
                )
                self.assertEqual(len(new), 15)
                self.assertTrue(all(row.ok for row in new))

    @time_machine.travel(START + 75 * MINUTE, tick=False)
    def test_workflow_keeps_collecting_when_hourly_repair_is_unavailable(self):
        for failure in ("missing", "trades", "reference"):
            with self.subTest(failure=failure):
                self.check_workflow_repair(failure)

    def check_workflow_repair(self, failure):
        market = {"exchange": Exchange.COINBASE, "api_symbol": f"BTC-{failure}"}
        symbol = self.get_symbol(**market)
        symbol.date_from = START.date()
        symbol.save(update_fields=["date_from"])
        workflow = get_workflow("http://testserver/", [market])
        (request,) = workflow["main"]["steps"][0]["getTradeData"]["parallel"]["for"][
            "in"
        ]
        full = self.reference(*range(75), span=75 * MINUTE)
        original = self.store(
            self.trades(*range(60)).drop(index=40), candles=full, symbol=symbol
        )
        self.assertIs(original.ok, False)

        def reference(*args, **kwargs):
            self.assertTrue(
                TradeData.objects.has_timestamps(
                    symbol, START + HOUR, START + 75 * MINUTE
                )
            )
            if failure == "reference":
                raise httpx2.ReadTimeout("reference")
            return full.iloc[:60]

        self.candles.reset_mock()
        self.candles.side_effect = reference
        with (
            self.assertLogs("quant_tick", level="WARNING") as log,
            patch.object(CoinbaseTrades, "get_candles", return_value=full.iloc[60:]),
            patch.object(
                CoinbaseTrades,
                "retry_minutes",
                return_value=None,
                side_effect=httpx2.ReadTimeout("trades")
                if failure == "trades"
                else None,
            ) as repair,
            patch.object(
                TradePaginator, "fetch", return_value=self.trades(*range(60, 75))
            ) as fresh,
            self.captureOnCommitCallbacks(execute=True),
        ):
            response = self.client.get(request["url"])
        self.assertEqual(response.json(), {"ok": True})
        self.candles.assert_called_once_with(
            symbol, START, START + HOUR, resolution="1m"
        )
        if failure != "missing":
            self.assertIn("continuing gap collection", log.output[0])
        if failure == "reference":
            repair.assert_not_called()
        else:
            repair.assert_called_once()
            self.assertEqual(repair.call_args.args[0], {START + 40 * MINUTE})
        fresh.assert_called_once_with(START + HOUR, START + 75 * MINUTE)
        saved, *new = TradeData.objects.filter(symbol=symbol)
        self.assertEqual(saved, original)
        self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 59)
        self.assertEqual(len(new), 15)
        self.assertTrue(all(row.ok for row in new))
        self.assertFalse(
            TaskState.objects.filter(**market, next_fetch_at__isnull=False).exists()
        )

    @time_machine.travel(START + 61 * MINUTE, tick=False)
    def test_workflow_collects_websocket_gap_after_shared_reference_timeout(self):
        symbol = self.archive_symbol(Exchange.BYBIT)
        symbol.date_from = START.date()
        symbol.save(update_fields=["date_from"])
        market = {"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}
        workflow = get_workflow("http://testserver/", [market])
        (request,) = workflow["main"]["steps"][0]["getTradeData"]["parallel"]["for"][
            "in"
        ]
        original = self.store(self.trades(0), symbol=symbol)
        WebSocketData.objects.create(
            **market,
            timestamp=START + HOUR,
            raw_trades=self.trades(60).to_dict("records"),
        )
        self.candles.side_effect = httpx2.ReadTimeout("reference")
        with (
            self.assertLogs("quant_tick", level="WARNING"),
            patch.object(
                BybitTradesWebSocket,
                "get_candles",
                return_value=self.reference(60, span=61 * MINUTE).iloc[60:],
            ),
            patch.object(BybitSpotTradesS3, "get_data_frame_chunks") as download,
        ):
            response = self.client.get(request["url"])
        self.assertEqual(response.json(), {"ok": True})
        self.candles.assert_called_once_with(
            symbol, START, START + 61 * MINUTE, resolution="1m"
        )
        download.assert_not_called()
        saved, new = TradeData.objects.filter(symbol=symbol)
        self.assertEqual(saved, original)
        self.assertIs(saved.ok, False)
        self.assertEqual(new.timestamp, START + HOUR)
        self.assertTrue(new.ok)

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_verified_hours_do_not_widen_the_reference_or_trigger_a_download(self):
        symbol = self.archive_symbol(Exchange.BYBIT)
        full = self.reference(0, 60, 120, span=3 * HOUR)
        for minute in (0, 60, 120):
            start = START + minute * MINUTE
            TradeData.write(
                symbol,
                start,
                start + HOUR,
                self.reference(span=3 * HOUR) if minute == 60 else full,
                raw_trades=self.trades(minute),
            )
        self.candles.return_value = full.iloc[60:120]
        storage = TradeData._meta.get_field(FileData.RAW).storage
        with (
            patch.object(BybitSpotTradesS3, "get_data_frame_chunks") as download,
            patch.object(storage, "open", wraps=storage.open) as reads,
            patch.object(storage, "save", wraps=storage.save) as writes,
        ):
            api(symbol, START, START + 3 * HOUR, retry=True)
        self.candles.assert_called_once_with(
            symbol, START + HOUR, START + 2 * HOUR, resolution="1m"
        )
        reads.assert_called_once()
        writes.assert_not_called()
        download.assert_not_called()
        self.assertEqual(TradeData.objects.filter(symbol=symbol, ok=True).count(), 3)

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_archive_work_is_bounded_by_the_requested_slice_of_each_utc_day(self):
        symbol = self.archive_symbol(Exchange.BYBIT)
        full = self.reference(1379, 1380, 1414, 1440, 1474, 1500, span=2 * DAY)
        for minute in (1380, 1440):
            start = START + minute * MINUTE
            TradeData.write(
                symbol, start, start + HOUR, full, raw_trades=self.trades(minute)
            )
        self.candles.side_effect = lambda s, lo, hi, **kwargs: full.loc[
            lo : hi - MINUTE
        ]
        midnight = START + DAY
        before = midnight - HOUR - MINUTE
        after = midnight + HOUR + MINUTE
        chunks = [
            [pd.DataFrame([self.archive_row(symbol, i) for i in minutes])]
            for minutes in ((1440, 1474, 1500, 1501), (1378, 1379, 1380, 1414))
        ]
        with patch.object(
            BybitSpotTradesS3, "get_data_frame_chunks", side_effect=chunks
        ) as download:
            api(symbol, before, after, retry=RETRY_INDETERMINATE)
        self.assertEqual(
            download.call_args_list, [call(midnight.date()), call(START.date())]
        )
        self.assertEqual(
            self.candles.call_args_list,
            [
                call(symbol, midnight, after, resolution="1m"),
                call(symbol, before, midnight, resolution="1m"),
            ],
        )
        rows = TradeData.objects.filter(symbol=symbol)
        self.assertEqual(
            [(r.timestamp, r.frequency, r.ok) for r in rows],
            [
                (before, 1, True),
                (midnight - HOUR, 60, True),
                (midnight, 60, True),
                (after - MINUTE, 1, True),
            ],
        )

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_mixed_retry_keeps_a_gap_filled_by_the_websocket_prepass(self):
        symbol = self.archive_symbol(Exchange.BYBIT)
        end = START + HOUR + MINUTE
        full = self.reference(0, 34, 60, span=end - START)
        self.store(self.trades(0), candles=full, symbol=symbol)
        self.candles.return_value = full
        WebSocketData.objects.create(
            exchange=symbol.exchange,
            api_symbol=symbol.api_symbol,
            timestamp=START + HOUR,
            raw_trades=[
                {
                    "uid": "777",
                    "timestamp": (START + HOUR).isoformat(),
                    "nanoseconds": 0,
                    "price": "150",
                    "notional": "1",
                    "volume": "150",
                    "tickRule": 1,
                }
            ],
        )
        archive = pd.DataFrame([self.archive_row(symbol, i) for i in (34, 60)])
        with (
            patch.object(
                BybitSpotTradesS3, "get_data_frame_chunks", return_value=[archive]
            ),
            patch.object(
                BybitTradesWebSocket,
                "get_candles",
                side_effect=AssertionError("duplicate reference"),
            ),
        ):
            api(symbol, START, end, retry=RETRY_INDETERMINATE)
        self.candles.assert_called_once()
        repaired, gap = TradeData.objects.filter(symbol=symbol)
        self.assertTrue(repaired.ok and gap.ok)
        self.assertEqual(repaired.json_data["candle"]["ticks"], 2)
        self.assertEqual(gap.get_data_frame(FileData.RAW).price.tolist(), [150])

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_mixed_binance_retry_keeps_inconclusive_hours_out_of_both_passes(self):
        for exchange, archive, rest in (
            (Exchange.BINANCE, BinanceTradesS3, BinanceTradesREST),
            (
                Exchange.BINANCE_FUTURES,
                BinanceFuturesTradesS3,
                BinanceFuturesTradesREST,
            ),
        ):
            with self.subTest(exchange=exchange):
                symbol = self.archive_symbol(exchange)
                active = (0, 60, 94, 120, 154, 180)
                full = self.reference(*active, span=4 * HOUR)
                (original,) = TradeData.write(
                    symbol,
                    START + HOUR,
                    START + 2 * HOUR,
                    full,
                    raw_trades=self.trades(60),
                )
                TradeData.write(
                    symbol,
                    START + 2 * HOUR,
                    START + 3 * HOUR,
                    full,
                    raw_trades=self.trades(120),
                )
                self.candles.return_value = full.drop(START + 94 * MINUTE)
                # Gaps surround an inconclusive hour and a repairable hour.
                rows = [self.archive_row(symbol, i) for i in active]
                with (
                    patch.object(
                        archive,
                        "get_data_frame_chunks",
                        return_value=[pd.DataFrame(rows)],
                    ) as download,
                    patch.object(
                        rest,
                        "get_candles",
                        side_effect=AssertionError("unexpected refresh"),
                    ),
                    patch.object(
                        rest,
                        "iter_api",
                        side_effect=AssertionError("unexpected REST trade request"),
                    ),
                ):
                    api(symbol, START, START + 4 * HOUR, retry=RETRY_INDETERMINATE)
                download.assert_called_once()
                first, unknown, repaired, last = TradeData.objects.filter(symbol=symbol)
                self.assertEqual(unknown, original)
                self.assertIs(unknown.ok, False)
                self.assertTrue(first.ok and repaired.ok and last.ok)
                self.assertEqual(repaired.json_data["candle"]["ticks"], 2)

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_daily_archive_repairs_one_minute_with_one_read_and_one_write(self):
        target = START + 754 * MINUTE
        for exchange, source in RETRY_ARCHIVES.items():
            with self.subTest(exchange=exchange):
                symbol = self.archive_symbol(exchange)
                full = self.reference(753, 754, 755, span=DAY).drop(columns="trades")
                full["volume"] = full.notional * Decimal(100)
                full.loc[target - MINUTE, "volume"] = Decimal(853)
                full.loc[target + MINUTE, "volume"] = Decimal(855)
                original = self.store(
                    self.trades(753, 755), DAY, candles=full, symbol=symbol
                )
                self.assertIs(original.ok, False)
                field = symbol.trade_data_fields[0]
                storage = getattr(original, field).storage
                self.candles.reset_mock()
                self.candles.return_value = full
                row = self.archive_row(symbol, 754)
                # The archive only supplies 12:34. Both neighbors must survive.
                with (
                    patch.object(
                        source,
                        "get_data_frame_chunks",
                        return_value=[pd.DataFrame([row])],
                    ) as archive,
                    patch.object(
                        source,
                        "get_candles",
                        side_effect=AssertionError("duplicate reference"),
                    ),
                    patch.object(storage, "open", wraps=storage.open) as read,
                    patch.object(storage, "save", wraps=storage.save) as write,
                ):
                    api(symbol, START, START + DAY, retry=True)
                    api(symbol, START, START + DAY, retry=RETRY_INDETERMINATE)
                read.assert_called_once()
                write.assert_called_once()
                archive.assert_called_once_with(START.date())
                self.candles.assert_called_once()
                saved = TradeData.objects.get(symbol=symbol)
                self.assertTrue(saved.ok)
                self.assertEqual((saved.frequency, saved.uid), (1440, original.uid))
                self.assertEqual(
                    saved.get_data_frame(field).price.tolist(), [853, 100, 855]
                )

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_incomplete_archive_cannot_replace_a_compacted_hour(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE)
        full = self.reference(0, 1, 2)
        original = self.store(self.trades(1), candles=full, symbol=symbol)
        self.candles.return_value = full
        with (
            patch.object(
                BinanceTradesS3,
                "get_data_frame_chunks",
                return_value=[pd.DataFrame([self._binance_row(0, 1)])],
            ),
            patch("quant_tick.models.Candle.invalidate_from") as invalidate,
            self.captureOnCommitCallbacks(execute=True),
        ):
            api(symbol, START, START + HOUR, retry=RETRY_INDETERMINATE)
        invalidate.assert_not_called()
        self.assertEqual(TradeData.objects.get(symbol=symbol), original)
        self.assertTrue(original.raw_data.storage.exists(original.raw_data.name))

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_mixed_retry_waits_for_archive_close_and_replays_only_on_success(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE)
        reference = self.reference(0, 0, 60, span=2 * HOUR)
        original = self.store(self.trades(0), candles=reference, symbol=symbol)
        self.candles.return_value = reference

        class Archive(list):
            def close(self):
                raise OSError("archive close failed")

        rows = [
            self._binance_row(0, 1),
            self._binance_row(0, 2),
            self._binance_row(1, 3),
        ]
        chunks = Archive([pd.DataFrame(rows)])
        with (
            patch.object(
                BinanceTradesS3,
                "get_data_frame_chunks",
                side_effect=[chunks, list(chunks)],
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            with self.assertRaisesRegex(OSError, "archive close failed"):
                api(symbol, START, START + 2 * HOUR, retry=True)
            self.assertEqual(TradeData.objects.get(symbol=symbol), original)
            self.assertTrue(original.raw_data.storage.exists(original.raw_data.name))
            api(symbol, START, START + 2 * HOUR, retry=True)
        saved, gap = TradeData.objects.filter(symbol=symbol)
        self.assertTrue(saved.ok and gap.ok)
        self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 2)
        self.assertFalse(original.raw_data.storage.exists(original.raw_data.name))

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_complete_day_waits_for_archive_validation_before_replacing_history(self):
        original, candle, _ = self._binance_day_with_stale_last_hour()
        rows = [self._binance_row(i, i + 1) for i in range(25)]
        with (
            patch.object(
                BinanceTradesS3, "get_candles", return_value=self.candles.return_value
            ),
            patch.object(
                BinanceTradesS3,
                "get_data_frame_chunks",
                return_value=iter([pd.DataFrame(rows[:24]), pd.DataFrame(rows[24:])]),
            ),
            self.captureOnCommitCallbacks(execute=True),
            self.assertRaisesRegex(ValueError, "outside UTC date"),
        ):
            api(original.symbol, START, START + DAY, retry=True)
        self.assertEqual(TradeData.objects.get(symbol=original.symbol), original)
        self.assertTrue(original.raw_data.storage.exists(original.raw_data.name))
        self.assertEqual(CandleData.objects.filter(candle=candle).count(), 24)

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_rest_followup_preserves_verified_archive_hours(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE)
        minutes = list(range(0, 24 * 60, 60))
        reference = self.reference(*minutes, 1380, span=DAY).drop(columns="trades")
        self.candles.return_value = reference
        self.store(
            self.trades(*minutes, 1380).drop(index=22),
            DAY,
            candles=reference,
            symbol=symbol,
        )
        archive = [self._binance_row(i, i + 1) for i in range(24) if i != 22]
        archive.append(self._binance_row(23, 25))
        # The REST page has the missing 22:00 fill but only one of the two 23:00 fills.
        page = [self._binance_row(i, i + 1, archive=False) for i in reversed(range(24))]
        with (
            patch.object(BinanceTradesS3, "get_candles", return_value=reference),
            patch.object(
                BinanceTradesS3,
                "get_data_frame_chunks",
                return_value=[pd.DataFrame(archive)],
            ),
            patch.object(
                BinanceTradesREST,
                "get_candles",
                side_effect=lambda a, b: reference.loc[a : b - MINUTE],
            ) as candles,
            patch.object(
                BinanceTradesREST, "iter_api", return_value=(page, True, None)
            ) as trades,
        ):
            api(symbol, START, START + DAY, retry=True)
        saved = TradeData.objects.get(symbol=symbol)
        self.assertEqual(saved.frequency, 1440)
        data = saved.get_data_frame(FileData.RAW)
        self.assertEqual(data.price.iloc[-2:].tolist(), [1480, 1480])
        self.assertTrue(saved.ok)
        candles.assert_not_called()
        trades.assert_called_once_with(START + 22 * HOUR, None)

    @time_machine.travel(START + 10 * DAY, tick=False)
    def test_missing_binance_candle_never_certifies_a_missing_trade(self):
        full = self.reference(0, 15)
        partial = full.drop(START + 15 * MINUTE)
        for exchange, controller in (
            (Exchange.BINANCE, BinanceTradesS3),
            (Exchange.BINANCE_FUTURES, BinanceFuturesTradesS3),
        ):
            futures = exchange == Exchange.BINANCE_FUTURES
            with self.subTest(exchange=exchange):
                symbol = self.get_symbol(
                    exchange=exchange,
                    symbol_type=SymbolType.PERPETUAL if futures else SymbolType.SPOT,
                    save_raw=not futures,
                    save_aggregated=futures,
                )
                original = self.store(self.trades(0), candles=full, symbol=symbol)
                self.assertIs(original.ok, False)
                with (
                    patch.object(
                        controller, "get_data_frame_chunks", return_value=None
                    ) as archive,
                    patch(
                        "quant_tick.exchanges.api.candles_api",
                        side_effect=[partial, full],
                    ) as recheck,
                ):
                    api(symbol, START, START + HOUR, retry=True)
                    original.refresh_from_db()
                    self.assertIs(original.ok, False)
                    api(symbol, START, START + HOUR, retry=True)
                    self.assertEqual(recheck.call_count, 2)
                    archive.assert_called_once()

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_archive_and_rest_must_verify_against_the_original_recheck(self):
        minutes = list(range(0, 24 * 60, 60))
        full = self.reference(*minutes, 1380, span=DAY).drop(columns="trades")
        partial = full.drop(START + 1381 * MINUTE)
        self.candles.return_value = full
        last = START + 23 * HOUR
        for archived, returned, expected, ok in (
            (2, 1, 2, True),  # the new reference confirms both archived fills
            (1, 2, 2, True),  # only REST has both fills
            (3, 1, 1, False),  # neither source matches the reference
        ):
            with self.subTest(archived=archived, returned=returned):
                symbol = self.get_symbol(exchange=Exchange.BINANCE)
                original = self.store(
                    self.trades(*minutes), DAY, candles=full, symbol=symbol
                )
                archive = [
                    self._binance_row(min(i, 23), i + 1) for i in range(23 + archived)
                ]
                page = [
                    self._binance_row(23, 24 + i, archive=False)
                    for i in reversed(range(returned))
                ]
                with (
                    patch.object(BinanceTradesS3, "get_candles", return_value=partial),
                    patch.object(
                        BinanceTradesS3,
                        "get_data_frame_chunks",
                        return_value=[pd.DataFrame(archive)],
                    ),
                    patch.object(
                        BinanceTradesREST, "get_candles", return_value=full.loc[last:]
                    ) as candles,
                    patch.object(
                        BinanceTradesREST, "iter_api", return_value=(page, True, None)
                    ) as trades,
                ):
                    api(symbol, START, START + DAY, retry=True)
                candles.assert_not_called()
                saved = TradeData.objects.get(symbol=symbol)
                self.assertEqual(saved.frequency, 1440)
                self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 23 + expected)
                self.assertIs(saved.ok, ok)
                self.assertEqual(saved == original, not ok)
                self.assertEqual(trades.call_count, int(archived != 2))

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_hourly_archive_uses_complete_reference_before_rest_followup(self):
        full = self.reference(0, 0).drop(columns="trades")
        partial = full.drop(START + MINUTE)
        conflict = self.reference(0, 0, 0).drop(columns="trades")
        self.candles.return_value = full
        for exchange, archive, rest in (
            (Exchange.BINANCE, BinanceTradesS3, BinanceTradesREST),
            (
                Exchange.BINANCE_FUTURES,
                BinanceFuturesTradesS3,
                BinanceFuturesTradesREST,
            ),
        ):
            futures = exchange == Exchange.BINANCE_FUTURES
            for retry, references, stored in (
                (RETRY_INDETERMINATE, [full], True),
                (RETRY_INDETERMINATE, [partial, full], True),
                (RETRY_INDETERMINATE, [partial, full], False),
                (True, [conflict, full], True),
            ):
                with self.subTest(
                    exchange=exchange,
                    retry=retry,
                    requests=len(references),
                    stored=stored,
                ):
                    symbol = self.get_symbol(
                        exchange=exchange,
                        symbol_type=SymbolType.PERPETUAL
                        if futures
                        else SymbolType.SPOT,
                        save_raw=not futures,
                        save_aggregated=futures,
                    )
                    if stored:
                        self.store(self.trades(0), candles=full, symbol=symbol)
                    rows = [self._binance_row(0, i, futures=futures) for i in (1, 2)]
                    page = [self._binance_row(0, 1, archive=False, futures=futures)]
                    with (
                        patch.object(archive, "get_candles", return_value=partial),
                        patch.object(
                            archive,
                            "get_data_frame_chunks",
                            return_value=[pd.DataFrame(rows)],
                        ),
                        patch.object(
                            rest, "get_candles", side_effect=references
                        ) as candles,
                        patch.object(
                            rest, "iter_api", return_value=(page, True, None)
                        ) as trades,
                    ):
                        api(symbol, START, START + HOUR, retry=retry)
                    saved = TradeData.objects.get(symbol=symbol)
                    field = FileData.AGGREGATED if futures else FileData.RAW
                    self.assertEqual(len(saved.get_data_frame(field)), 2)
                    self.assertIs(saved.ok, True)
                    self.assertEqual(
                        candles.call_args_list,
                        [] if stored else [call(START, START + HOUR)] * len(references),
                    )
                    trades.assert_not_called()

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_interrupted_hourly_followup_preserves_original_file_and_candles(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE)
        full = self.reference(0, 0)
        self.candles.return_value = full
        original = self.store(self.trades(0), candles=full, symbol=symbol)
        candle = TimeBasedCandle.objects.create(
            symbol=symbol, json_data={"window": "1h", "source_data": FileData.RAW}
        )
        candle.candles(START, START + HOUR)
        saved = CandleData.objects.get(candle=candle)
        archive = pd.DataFrame([self._binance_row(0, i) for i in (1,)])
        with (
            patch.object(BinanceTradesS3, "get_candles", return_value=full),
            patch.object(
                BinanceTradesS3, "get_data_frame_chunks", return_value=[archive]
            ),
            patch.object(
                BinanceTradesREST,
                "iter_api",
                side_effect=RuntimeError("interrupted"),
            ),
            self.captureOnCommitCallbacks(execute=True),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            api(symbol, START, START + HOUR, retry=RETRY_INDETERMINATE)
        self.assertEqual(TradeData.objects.get(symbol=symbol), original)
        self.assertTrue(original.raw_data.storage.exists(original.raw_data.name))
        self.assertEqual(CandleData.objects.get(candle=candle), saved)

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_one_archive_for_two_hours_only_replaces_the_verified_repair(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE)
        full = self.reference(0, 0, 60, 60, span=2 * HOUR)
        for start in (START, START + HOUR):
            TradeData.write(
                symbol, start, start + HOUR, full, raw_trades=self.trades(0, 60)
            )
        self.candles.side_effect = lambda s, lo, hi, **kwargs: full.loc[
            lo : hi - MINUTE
        ]
        rows = [self._binance_row(0, i) for i in (1, 2, 3)] + [self._binance_row(1, 4)]
        page = [
            self._binance_row(h, i, archive=False) for h, i in ((1, 3), (1, 2), (0, 1))
        ]
        with (
            patch.object(BinanceTradesS3, "get_candles", return_value=full),
            patch.object(
                BinanceTradesS3,
                "get_data_frame_chunks",
                return_value=[pd.DataFrame(rows)],
            ) as download,
            patch.object(
                BinanceTradesREST,
                "get_candles",
                side_effect=lambda lo, hi: full.loc[lo : hi - MINUTE],
            ),
            patch.object(
                BinanceTradesREST, "iter_api", return_value=(page, True, None)
            ),
        ):
            api(symbol, START, START + 2 * HOUR, retry=True)
        download.assert_called_once()
        saved = TradeData.objects.filter(symbol=symbol)
        self.assertEqual(
            [(len(r.get_data_frame(FileData.RAW)), r.ok) for r in saved],
            [(1, False), (2, True)],
        )

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_binance_preserves_archive_minutes_among_verified_minutes(self):
        for exchange, archive, rest in (
            (Exchange.BINANCE, BinanceTradesS3, BinanceTradesREST),
            (
                Exchange.BINANCE_FUTURES,
                BinanceFuturesTradesS3,
                BinanceFuturesTradesREST,
            ),
        ):
            futures = exchange == Exchange.BINANCE_FUTURES
            rows = [self._binance_row(0, i, futures=futures) for i in (1, 2, 3)]
            stale = self._binance_row(0, 1, archive=False, futures=futures)
            for retry in (True, RETRY_INDETERMINATE):
                with self.subTest(exchange=exchange, retry=retry):
                    symbol = self.get_symbol(
                        exchange=exchange,
                        symbol_type=SymbolType.PERPETUAL
                        if futures
                        else SymbolType.SPOT,
                        save_raw=not futures,
                        save_aggregated=futures,
                    )
                    full = self.reference(0, 0, 0)
                    failed = self.store(
                        self.trades(0, 0), MINUTE, candles=full, symbol=symbol
                    )
                    protected = TradeData.write(
                        symbol,
                        START + MINUTE,
                        START + HOUR,
                        full,
                        raw_trades=pd.DataFrame(),
                    )
                    self.assertIs(failed.ok, False)
                    self.assertEqual(len(protected), 59)
                    with (
                        patch.object(
                            archive,
                            "get_candles",
                            return_value=self.reference(0, 0, 0, 0),
                        ),
                        patch.object(
                            archive,
                            "get_data_frame_chunks",
                            return_value=[pd.DataFrame(rows)],
                        ),
                        patch.object(
                            rest, "get_candles", return_value=full.iloc[:1]
                        ) as fresh,
                        patch.object(
                            rest, "iter_api", return_value=([stale], True, None)
                        ) as fetch,
                    ):
                        api(symbol, START, START + HOUR, retry=retry)
                    saved = list(TradeData.objects.filter(symbol=symbol))
                    self.assertEqual(saved[1:], protected)
                    self.assertEqual(saved[0].json_data["candle"]["ticks"], 3)
                    self.assertIs(saved[0].ok, True)
                    fresh.assert_called_once_with(START, START + MINUTE)
                    fetch.assert_not_called()

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_grouped_retry_downloads_only_minutes_still_missing_archive_fills(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE)
        full = self.reference(0, 0, 1, 1, 2, 2)
        failed = self.store(self.trades(0), MINUTE, candles=full, symbol=symbol)
        (unknown,) = TradeData.write(
            symbol,
            START + MINUTE,
            START + 2 * MINUTE,
            pd.DataFrame(),
            raw_trades=self.trades(1),
        )
        self.assertIs(failed.ok, False)
        self.assertIsNone(unknown.ok)
        # Minute two is missing. The rest of the hour is already verified.
        protected = TradeData.write(
            symbol, START + 3 * MINUTE, START + HOUR, full, raw_trades=pd.DataFrame()
        )
        rows = [
            self._binance_row(0, uid, minute=minute)
            for minute, uid in ((0, 1), (0, 2), (1, 3), (2, 5), (2, 6))
        ]
        page = [self._binance_row(0, uid, minute=1, archive=False) for uid in (4, 3)]
        with (
            patch.object(
                BinanceTradesS3,
                "get_candles",
                return_value=self.reference(0, 0, 0, 1, 1, 2, 2),
            ),
            patch.object(
                BinanceTradesS3,
                "get_data_frame_chunks",
                return_value=[pd.DataFrame(rows)],
            ),
            patch.object(
                BinanceTradesREST, "get_candles", return_value=full.iloc[:3]
            ) as fresh,
            patch.object(
                BinanceTradesREST, "iter_api", return_value=(page, True, None)
            ) as fetch,
        ):
            api(symbol, START, START + HOUR, retry=RETRY_INDETERMINATE)
        fresh.assert_called_once_with(START, START + 3 * MINUTE)
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[0], START + MINUTE)
        saved = list(TradeData.objects.filter(symbol=symbol))
        self.assertEqual(saved[3:], protected)
        self.assertTrue(all(row.ok is True for row in saved))
        self.assertEqual(
            [len(row.get_data_frame(FileData.RAW)) for row in saved[:3]], [2, 2, 2]
        )

    @time_machine.travel(START + 3 * MINUTE, tick=False)
    def test_sentry_only_counts_minutes_still_missing_after_archive_recovery(self):
        for exchange, reader in (
            (Exchange.BINANCE, BinanceTradesREST),
            (Exchange.BYBIT, BybitTradesWebSocket),
        ):
            for recovered in (1, 2):
                with self.subTest(exchange=exchange, recovered=recovered):
                    self.check_empty_prepass(exchange, reader, recovered)

    def check_empty_prepass(self, exchange, reader, recovered):
        symbol = self.archive_symbol(exchange)
        end = START + 2 * MINUTE
        quiet = self.reference(span=2 * MINUTE)
        original = TradeData.write(
            symbol, START, end, quiet, raw_trades=self.trades(0, 1)
        )
        active = range(recovered)
        candles = self.reference(*active, span=2 * MINUTE)
        archive = pd.DataFrame([self.archive_row(symbol, i) for i in active])
        source = RETRY_ARCHIVES[exchange]
        events = []
        with (
            sentry_sdk.init(
                dsn="https://public@example.invalid/1",
                transport=events.append,
                default_integrations=False,
                integrations=[LoggingIntegration(level=None)],
            ),
            patch.object(reader, "get_candles", return_value=quiet) as prepass,
            patch.object(source, "get_candles", return_value=candles),
            patch.object(source, "get_data_frame_chunks", return_value=[archive]),
        ):
            api(symbol, START, end, retry=RETRY_INDETERMINATE)
        self.assertTrue(prepass.called)
        current = list(TradeData.objects.filter(symbol=symbol))
        self.assertTrue(all(row.ok and row.has_trades for row in current[:recovered]))
        self.assertEqual(current[recovered:], original[recovered:])
        self.assertEqual(len(events), 2 - recovered)
        if events:
            self.assertEqual(events[0]["extra"]["affected_minutes"], 1)
            self.assertEqual(
                events[0]["extra"]["example_minute"], (START + MINUTE).isoformat()
            )

    @time_machine.travel(START + 3 * MINUTE, tick=False)
    def test_aborted_staged_recovery_keeps_the_empty_retry_alert(self):
        symbol = self.archive_symbol(Exchange.BINANCE)
        original = self.store(self.trades(0), MINUTE, symbol=symbol)
        active = self.reference(0, span=MINUTE)
        archive = pd.DataFrame([self.archive_row(symbol, 0)])

        def fail_after_insert():
            if TradeData.objects.filter(symbol=symbol, ok=True).exists():
                raise RuntimeError("lost lease after insert")

        with (
            patch.object(
                BinanceTradesREST, "get_candles", return_value=self.reference()
            ),
            patch.object(BinanceTradesS3, "get_candles", return_value=active),
            patch.object(
                BinanceTradesS3, "get_data_frame_chunks", return_value=[archive]
            ),
            self.assertLogs("quant_tick", level="ERROR") as reports,
            self.assertRaisesRegex(RuntimeError, "lost lease after insert"),
        ):
            api(
                symbol,
                START,
                START + MINUTE,
                retry=RETRY_INDETERMINATE,
                assert_lease_owned=fail_after_insert,
            )
        self.assertEqual(TradeData.objects.get(symbol=symbol), original)
        self.assertEqual(len(reports.records), 1)
        self.assertEqual(reports.records[0].example_minute, START.isoformat())

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_empty_archive_and_rest_retries_report_once_and_keep_both_minutes(self):
        symbol = self.get_symbol(exchange=Exchange.BINANCE)
        failed, stale = TradeData.write(
            symbol,
            START,
            START + 2 * MINUTE,
            self.reference(),
            raw_trades=self.trades(0, 1).assign(uid=[1, 2]),
        )
        # The archive has no fills in the requested minutes. Even a later
        # zero candle for the second minute cannot displace saved fills.
        archive = pd.DataFrame([self._binance_row(1, 3)])
        with (
            patch.object(
                BinanceTradesS3, "get_data_frame_chunks", return_value=[archive]
            ),
            patch.object(BinanceTradesS3, "get_candles", return_value=pd.DataFrame()),
            patch.object(
                BinanceTradesREST,
                "get_candles",
                side_effect=[pd.DataFrame(), self.reference().iloc[1:2]],
            ),
            patch.object(
                BinanceTradesREST, "iter_api", return_value=([], True, None)
            ) as fetch,
            self.assertLogs("quant_tick", level="ERROR") as reports,
        ):
            api(symbol, START, START + 2 * MINUTE, retry=True)
        self.assertEqual(len(reports.records), 1)
        self.assertEqual(reports.records[0].affected_minutes, 2)
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[0], START)
        self.assertEqual(list(TradeData.objects.filter(symbol=symbol)), [failed, stale])

    @time_machine.travel(START + 2 * DAY, tick=False)
    def test_phoenix_keeps_failed_fills_and_writes_all_uncovered_minutes(self):
        for retry in (True, RETRY_INDETERMINATE):
            with self.subTest(retry=retry):
                symbol = self.get_symbol(
                    exchange=Exchange.PHOENIX,
                    api_symbol="BTC",
                    symbol_type=SymbolType.PERPETUAL,
                )
                ref = self.reference(0, 0, 15, 59)
                original = self.store(
                    self.trades(0), MINUTE, candles=ref, symbol=symbol
                )
                self.assertIs(original.ok, False)
                ref["trades"] = ref.trades.astype(object)
                ref.loc[START, "trades"] = None
                ref.loc[START + 59 * MINUTE, "trades"] = None
                self.fetch.reset_mock()
                self.fetch.return_value = self.trades(0, 0, 15, 59)
                with patch.object(PhoenixTrades, "get_candles", return_value=ref):
                    api(symbol, START, START + HOUR, retry=retry)
                self.fetch.assert_called_once_with(START, START + HOUR)
                saved = list(TradeData.objects.filter(symbol=symbol))
                self.assertEqual(len(saved), 60)
                self.assertEqual(saved[0], original)
                self.assertIs(saved[0].ok, False)
                self.assertTrue(all(r.ok is True for r in saved[1:59]))
                self.assertIsNone(saved[59].ok)
                self.assertEqual(
                    [
                        r.get_data_frame(FileData.RAW).price.tolist()
                        for r in (saved[0], saved[15], saved[59])
                    ],
                    [[100], [115], [159]],
                )

    def test_bybit_and_deribit_need_complete_minute_coverage(self):
        full = self.reference(0, 15).drop(columns="trades")
        full["volume"] = full.notional * Decimal(100)
        partial = full.drop(START + 15 * MINUTE)
        for exchange in (
            Exchange.BYBIT,
            Exchange.BYBIT_LINEAR,
            Exchange.BYBIT_INVERSE,
            Exchange.DERIBIT,
        ):
            with self.subTest(exchange=exchange):
                symbol = self.get_symbol(
                    exchange=exchange,
                    symbol_type=SymbolType.SPOT
                    if exchange == Exchange.BYBIT
                    else SymbolType.PERPETUAL,
                )
                original = self.store(self.trades(0), candles=full, symbol=symbol)
                self.assertIs(original.ok, False)
                self.candles.return_value = partial
                with patch("quant_tick.exchanges.api.trades_api") as collect:
                    api(symbol, START, START + HOUR, retry=True)
                    original.refresh_from_db()
                    self.assertIs(original.ok, False)
                    saved = self.store(self.trades(0), candles=partial, symbol=symbol)
                    self.assertIsNone(saved.ok)
                    api(symbol, START, START + HOUR, retry=RETRY_INDETERMINATE)
                    saved.refresh_from_db()
                    self.assertIsNone(saved.ok)
                    self.candles.return_value = full.copy()
                    self.candles.return_value.loc[START + 15 * MINUTE] = Decimal(0)
                    api(symbol, START, START + HOUR, retry=RETRY_INDETERMINATE)
                    saved.refresh_from_db()
                    self.assertTrue(saved.ok)
                    collect.assert_not_called()

    def test_initial_binance_write_requires_complete_reference_minutes(self):
        partial = self.reference(0).drop(START + 15 * MINUTE)
        for exchange in (Exchange.BINANCE, Exchange.BINANCE_FUTURES):
            with self.subTest(exchange=exchange):
                futures = exchange == Exchange.BINANCE_FUTURES
                symbol = self.get_symbol(
                    exchange=exchange,
                    symbol_type=SymbolType.PERPETUAL if futures else SymbolType.SPOT,
                    save_raw=not futures,
                    save_aggregated=futures,
                )
                saved = self.store(self.trades(0), candles=partial, symbol=symbol)
                self.assertIsNone(saved.ok)
                self.assertEqual(
                    len(saved.get_data_frame(symbol.trade_data_fields[0])), 1
                )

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

    def test_bitfinex_keeps_fills_when_both_candles_and_trades_omit_a_minute(self):
        symbol = self.get_symbol(exchange=Exchange.BITFINEX, api_symbol="tBTCUSD")
        original = self.store(self.trades(0, 1, 2), symbol=symbol)
        ref = self.reference(0, 2, 2).drop(columns="trades")
        self.candles.return_value = ref.iloc[[0, 2]]
        with patch.object(
            BitfinexTrades,
            "fetch_rest_data_frame",
            side_effect=[self.trades(1, 2, 2), self.trades(2, 2)],
        ) as fetch:
            with self.assertNoLogs("quant_tick", level="ERROR"):
                api(symbol, START, START + HOUR, retry=True)
            self.assertEqual(TradeData.objects.get(symbol=symbol), original)
            with self.assertLogs("quant_tick", level="ERROR") as reports:
                api(symbol, START, START + HOUR, retry=True)
        self.assertEqual(
            reports.records[0].example_minute, (START + MINUTE).isoformat()
        )
        self.assertEqual(
            fetch.call_args_list, [call(START + MINUTE, START + 3 * MINUTE)] * 2
        )
        saved = TradeData.objects.get(symbol=symbol)
        self.assertEqual(saved, original)
        self.assertFalse(saved.ok)
        self.assertEqual(
            saved.get_data_frame(FileData.RAW).price.tolist(), [100, 101, 102]
        )

    def test_deribit_replaces_the_same_minutes_in_all_enabled_files(self):
        for raw, aggregated, filtered in product((False, True), repeat=3):
            if raw or aggregated or filtered:
                with self.subTest(raw=raw, aggregated=aggregated, filtered=filtered):
                    self.check_storage_combination(raw, aggregated, filtered)

    def check_storage_combination(self, raw, aggregated, filtered):
        symbol = self.get_symbol(
            exchange=Exchange.DERIBIT,
            api_symbol="BTC-PERPETUAL",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=raw,
            save_aggregated=aggregated,
            significant_trade_filter=1000 if filtered else 0,
        )
        original = self.store(self.trades(0, 2, 59), symbol=symbol)
        self.candles.return_value = self.reference(0, 2, 2, 59)
        with patch.object(
            DeribitTrades, "fetch_rest_data_frame", return_value=self.trades(2, 2)
        ) as fetch:
            api(symbol, START, START + HOUR, retry=True)
        fetch.assert_called_once_with(START + 2 * MINUTE, START + 3 * MINUTE)
        saved = TradeData.objects.get(symbol=symbol)
        self.assertTrue(saved.ok)
        self.assertEqual(saved.uid, original.uid)
        self.assertEqual(saved.json_data["candle"]["ticks"], 4)
        for field in FileData:
            self.assertEqual(
                saved.has_data_frame(field), field in symbol.trade_data_fields
            )
        if raw:
            self.assertEqual(len(saved.get_data_frame(FileData.RAW)), 4)
        if aggregated:
            self.assertEqual(
                saved.get_data_frame(FileData.AGGREGATED).ticks.tolist(), [1, 2, 1]
            )
        if filtered:
            self.assertEqual(
                saved.get_data_frame(FileData.FILTERED).totalTicks.tolist(), [1, 2, 1]
            )

    def test_coinbase_walks_ids_once_and_repairs_only_the_failed_minutes(self):
        symbol = self.get_symbol(exchange=Exchange.COINBASE, api_symbol="BTC-USD")
        full = self.reference(1, 2, 3, 4, 5)
        saved = self.store(self.trades(1, 3, 5), candles=full, symbol=symbol)
        self.candles.return_value = full
        data = [
            {
                "trade_id": i,
                "time": (START + i * MINUTE).isoformat(),
                "price": "900",
                "size": "1",
                "side": "sell",
            }
            for i in reversed(range(1, 6))
        ]
        with patch.object(
            CoinbaseTrades, "iter_api", return_value=(data, True, None)
        ) as fetch:
            # The first failed minute precedes the rolling window.
            api(symbol, START + 3 * MINUTE, START + HOUR, retry=True)
            api(symbol, START, START + HOUR, retry=True)
        fetch.assert_called_once_with(START + 2 * MINUTE, None)
        current = TradeData.objects.get(symbol=symbol)
        self.assertTrue(current.ok)
        self.assertEqual(current.uid, saved.uid)
        self.assertEqual(
            current.get_data_frame(FileData.RAW).price.tolist(),
            [101, 900, 103, 900, 105],
        )

    def test_partial_retry_rechecks_the_whole_hour_and_only_collects_real_gaps(self):
        self.store(self.trades(10))
        self.candles.return_value = self.reference(10)
        with patch("quant_tick.exchanges.api.phoenix_trades") as collect:
            api(self.symbol, START + 15 * MINUTE, START + 45 * MINUTE, retry=True)
            self.candles.assert_called_once_with(
                self.symbol, START, START + HOUR, resolution="1m"
            )
            collect.assert_not_called()
            self.fetch.assert_not_called()
            self.assertTrue(TradeData.objects.get().ok)
            TradeData.objects.filter(symbol=self.symbol).update(ok=False)
            api(self.symbol, START - MINUTE, START + HOUR + MINUTE, retry=True)
        self.assertEqual(
            [
                (c.kwargs["timestamp_from"], c.kwargs["timestamp_to"])
                for c in collect.call_args_list
            ],
            [
                (START + HOUR, START + HOUR + MINUTE),
                (START - MINUTE, START),
            ],
        )
        self.assertTrue(TradeData.objects.get().ok)

    def test_manual_retry_requires_full_bounds_before_fetching_or_writing(self):
        for span, flag, until in (
            (HOUR, "--retry", "2026-01-05 01:00"),
            (DAY, "--retry-indeterminate", "2026-01-06 00:00"),
        ):
            with self.subTest(span=span):
                symbol = self.archive_symbol(Exchange.BYBIT)
                saved = self.store(
                    self.trades(0, 40),
                    span,
                    symbol=symbol,
                    candles=pd.DataFrame()
                    if span == DAY
                    else self.reference(span=span),
                )
                with (
                    patch("quant_tick.exchanges.api.trades_api") as collect,
                    self.assertRaisesMessage(
                        CommandError, f"from 2026-01-05 00:00 to {until} UTC"
                    ),
                ):
                    call_command(
                        "trades",
                        flag,
                        code_name=[symbol.code_name],
                        date_from="2026-01-05",
                        time_from="00:15",
                        date_to="2026-01-05",
                        time_to="01:15",
                    )
                self.candles.assert_not_called()
                collect.assert_not_called()
                self.assertEqual(TradeData.objects.get(symbol=symbol), saved)

    def test_partial_summary_only_retry_keeps_the_hour_and_collects_new_minutes(self):
        symbol = self.get_symbol(exchange=Exchange.COINBASE, save_raw=False)
        original = self.store(self.trades(0, 40), symbol=symbol)
        with patch("quant_tick.exchanges.api.coinbase_trades") as collect:
            api(symbol, START + 15 * MINUTE, START + 75 * MINUTE, retry=True)
        self.candles.assert_not_called()
        collect.assert_called_once()
        self.assertEqual(collect.call_args.kwargs["timestamp_from"], START + HOUR)
        self.assertEqual(collect.call_args.kwargs["timestamp_to"], START + 75 * MINUTE)
        self.assertEqual(TradeData.objects.get(symbol=symbol), original)

    def test_recheck_under_lock_skips_concurrent_change(self):
        saved = self.store(self.trades(0))
        self.candles.return_value = self.reference(0, 1)

        def change_source(*args):
            TradeData.objects.filter(pk=saved.pk).update(ok=True)
            return self.trades(1)

        self.fetch.side_effect = change_source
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

    def test_empty_phoenix_reply_preserves_trades_if_reporting_fails(self):
        fill = self.trades(0).assign(volume=Decimal(0), notional=Decimal(0))
        saved = self.store(fill)
        self.fetch.return_value = pd.DataFrame()
        self.candles.return_value = self.reference().drop(columns="trades")
        with self.assertNoLogs("quant_tick", level="ERROR"):
            api(self.symbol, START, START + HOUR, retry=True)
        self.fetch.assert_not_called()
        self.assertEqual(TradeData.objects.get().pk, saved.pk)
        self.candles.return_value = self.reference()
        with patch(
            "quant_tick.services.trade_retries.logger.error",
            side_effect=RuntimeError("offline"),
        ) as report:
            api(self.symbol, START, START + HOUR, retry=True)
        report.assert_called_once()
        current = TradeData.objects.get()
        self.assertEqual(current, saved)
        self.assertIs(current.ok, False)

    def test_phoenix_rechecks_missing_count_even_when_both_quantities_are_zero(self):
        minute = START + 15 * MINUTE
        reference = self.reference()
        reference["volume"] = Decimal(0)
        reference["trades"] = reference.trades.astype(object)
        reference.loc[minute, "trades"] = 1
        original = self.store(pd.DataFrame(), candles=reference)
        self.assertIs(original.ok, False)
        reference.loc[minute, "trades"] = None
        self.candles.return_value = reference
        fill = self.trades(15)
        fill["notional"] = fill["volume"] = Decimal(0)
        self.fetch.side_effect = [pd.DataFrame(), fill]
        api(self.symbol, START, START + HOUR, retry=True)
        self.fetch.assert_not_called()
        original.refresh_from_db()
        self.assertIs(original.ok, False)
        reference.loc[minute, "trades"] = 1
        api(self.symbol, START, START + HOUR, retry=True)
        original.refresh_from_db()
        self.assertIs(original.ok, False)
        api(self.symbol, START, START + HOUR, retry=True)
        self.assertEqual(self.fetch.call_args_list, [call(minute, minute + MINUTE)] * 2)
        repaired = TradeData.objects.get(symbol=self.symbol)
        self.assertTrue(repaired.ok)
        self.assertEqual(repaired.json_data["candle"]["ticks"], 1)

    def test_phoenix_missing_count_can_hide_an_extra_fill_in_an_active_minute(self):
        minute = START + 15 * MINUTE
        reference = self.reference(15)
        reference["volume"] = reference.notional * Decimal(115)
        reference.loc[minute, "trades"] = 2
        original = self.store(self.trades(15), candles=reference)
        self.assertIs(original.ok, False)
        reference["trades"] = reference.trades.astype(object)
        reference.loc[minute, "trades"] = None
        self.candles.return_value = reference
        fills = self.trades(15, 15)
        fills.loc[1, ["notional", "volume"]] = Decimal(0)
        self.fetch.return_value = fills
        api(self.symbol, START, START + HOUR, retry=True)
        self.fetch.assert_not_called()
        original.refresh_from_db()
        self.assertIs(original.ok, False)
        reference.loc[minute, "trades"] = 2
        api(self.symbol, START, START + HOUR, retry=True)
        self.fetch.assert_called_once_with(minute, minute + MINUTE)
        saved = TradeData.objects.get()
        self.assertTrue(saved.ok)
        self.assertEqual(saved.get_data_frame(FileData.RAW).notional.tolist(), [1, 0])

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
