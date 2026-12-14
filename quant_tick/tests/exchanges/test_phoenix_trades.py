from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase, TestCase, override_settings

from quant_tick.constants import RETRY_INDETERMINATE, Exchange, SymbolType
from quant_tick.exchanges.api import api
from quant_tick.exchanges.phoenix.controllers import PhoenixTrades
from quant_tick.exchanges.phoenix.trades import get_trades, has_trades
from quant_tick.models import Symbol, TradeData


def fill(timestamp, *, base="0.1", quote="-100", signature="same-transaction"):
    return {
        "marketSymbol": "BTC",
        "timestamp": timestamp.isoformat(),
        "baseQty": base,
        "quoteQty": quote,
        "price": "1000",
        "transactionSignature": signature,
        "instructionType": "PlaceMarketOrder",
    }


class PhoenixTradePageTest(SimpleTestCase):
    def test_rejects_invalid_or_stalled_pages(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        for page, message in (
            ({"data": [], "hasMore": True, "nextCursor": "next"}, "did not advance"),
            ({"data": [fill(end)], "hasMore": False}, "outside"),
            (
                {
                    "data": [fill(start), fill(start + timedelta(seconds=1))],
                    "hasMore": False,
                },
                "newest first",
            ),
            ({"data": [], "hasMore": "false"}, "malformed"),
        ):
            for query in (get_trades, has_trades):
                with (
                    self.subTest(page=page, query=query.__name__),
                    patch(
                        "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                        return_value=page,
                    ),
                    self.assertRaisesRegex((ValueError, TypeError), message),
                ):
                    query("BTC", start, end)

    def test_rejects_repeated_cursor(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        with (
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                return_value={
                    "data": [fill(start)],
                    "hasMore": True,
                    "nextCursor": "next",
                },
            ),
            self.assertRaisesRegex(ValueError, "did not advance"),
        ):
            get_trades("BTC", start, end)


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class PhoenixTradeCollectionTest(TestCase):
    def test_missing_count_preserves_active_minute_until_all_fills_are_confirmed(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        first = fill(start)
        zero = fill(start + timedelta(seconds=1), base="0", quote="0")
        last = fill(start + timedelta(seconds=2))
        for minutes in (1, 60, 1440):
            for retry in (True, RETRY_INDETERMINATE):
                with self.subTest(minutes=minutes, retry=retry):
                    end = start + timedelta(minutes=minutes)
                    symbol = Symbol.objects.create(
                        exchange=Exchange.PHOENIX,
                        api_symbol="BTC",
                        symbol_type=SymbolType.PERPETUAL,
                        save_raw=True,
                    )
                    candles = pd.DataFrame(
                        {"notional": Decimal(0), "trades": 0},
                        index=pd.date_range(start, end, freq="min", inclusive="left"),
                    )
                    candles.loc[start] = [Decimal("0.2"), 3]
                    candles["trades"] = candles.trades.astype(object)
                    with (
                        patch(
                            "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                            return_value=candles,
                        ),
                        patch(
                            "quant_tick.exchanges.api.candles_api", return_value=candles
                        ),
                        patch(
                            "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                            return_value={"data": [zero, first], "hasMore": False},
                        ) as request,
                    ):
                        reader = PhoenixTrades(symbol, start, end, None)
                        raw = reader.fetch_rest_data_frame(start, end)
                        (original,) = TradeData.write(
                            symbol, start, end, candles, raw_trades=raw
                        )
                        self.assertIs(original.ok, False)
                        candles.loc[start, "trades"] = None
                        request.return_value = {"data": [last, first], "hasMore": False}
                        api(symbol, start, end, retry=retry)
                        saved = TradeData.objects.get(symbol=symbol)
                        self.assertEqual(saved.pk, original.pk)
                        self.assertIs(saved.ok, False)
                        self.assertEqual(
                            saved.get_data_frame("raw_data").notional.tolist(),
                            [Decimal("0.1"), 0],
                        )
                        candles.loc[start, "trades"] = 3
                        request.return_value = {
                            "data": [last, zero, first],
                            "hasMore": False,
                        }
                        api(symbol, start, end, retry=retry)
                        saved = TradeData.objects.get(symbol=symbol)
                        self.assertIs(saved.ok, True)
                        self.assertEqual(
                            saved.get_data_frame("raw_data").notional.tolist(),
                            [Decimal("0.1"), 0, Decimal("0.1")],
                        )

    def test_empty_retry_without_count_cannot_hide_a_zero_quantity_fill(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        for retry in (True, RETRY_INDETERMINATE):
            with self.subTest(retry=retry):
                symbol = Symbol.objects.create(
                    exchange=Exchange.PHOENIX,
                    api_symbol="BTC",
                    symbol_type=SymbolType.PERPETUAL,
                    save_raw=True,
                )
                candles = pd.DataFrame(
                    {"notional": Decimal(0), "volume": Decimal(0), "trades": [1]},
                    index=[start],
                )
                with (
                    patch(
                        "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                        return_value=candles,
                    ),
                    patch(
                        "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                        return_value={"data": [], "hasMore": False},
                    ) as request,
                ):
                    api(symbol, start, end, retry=retry)
                    original = TradeData.objects.get(symbol=symbol)
                    self.assertIs(original.ok, False)
                    candles["trades"] = None
                    api(symbol, start, end, retry=retry)
                    saved = TradeData.objects.get(symbol=symbol)
                    self.assertIs(saved.ok, False)
                    self.assertEqual(saved.pk, original.pk)
                    candles["trades"] = 1
                    request.return_value = {
                        "data": [fill(start, base="0", quote="0")],
                        "hasMore": False,
                    }
                    api(symbol, start, end, retry=retry)
                    saved = TradeData.objects.get(symbol=symbol)
                    self.assertTrue(saved.ok)
                    self.assertEqual(saved.json_data["candle"]["ticks"], 1)
                    self.assertEqual(request.call_count, 3)

    def test_empty_phoenix_minutes_need_explicit_zero_counts(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        symbol = Symbol(exchange=Exchange.PHOENIX, save_raw=True)
        candles = pd.DataFrame({"notional": [Decimal(0)]}, index=[start])
        for count in ("absent", None, 0, 1):
            with self.subTest(count=count):
                if count != "absent":
                    candles["trades"] = count
                ok = TradeData.validate(
                    symbol, start, end, candles, raw_trades=pd.DataFrame()
                )
                self.assertIs(ok, None if count in ("absent", None) else count == 0)

    def test_boolean_trade_count_cannot_certify_a_zero_quantity_fill_as_empty(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=True,
        )
        candle = {
            "time": int(start.timestamp() * 1000),
            **dict.fromkeys(("open", "high", "low", "close"), "1000"),
            "volume": "0",
            "volumeQuote": "0",
            "tradeCount": False,
        }
        with (
            patch(
                "quant_tick.controllers.rest.get_current_time",
                return_value=start + timedelta(minutes=20),
            ),
            patch(
                "quant_tick.exchanges.phoenix.candles.get_phoenix_response",
                return_value=[candle],
            ),
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                return_value={
                    "data": [fill(start, base="0", quote="0")],
                    "hasMore": False,
                },
            ) as request,
        ):
            with self.assertRaisesRegex(TypeError, "trade count"):
                api(symbol, start, end)
            self.assertFalse(TradeData.objects.filter(symbol=symbol).exists())
            candle["tradeCount"] = 1
            api(symbol, start, end, retry=True)
            request.assert_called_once()
            saved = TradeData.objects.get(symbol=symbol)
            self.assertTrue(saved.ok)
            self.assertEqual(saved.json_data["candle"]["ticks"], 1)
            self.assertEqual(len(saved.get_data_frame("raw_data")), 1)

    def test_missing_zero_quantity_fill_remains_retryable(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=True,
        )
        with (
            patch(
                "quant_tick.controllers.rest.get_current_time",
                return_value=start + timedelta(minutes=20),
            ),
            patch(
                "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                return_value=pd.DataFrame(
                    {"notional": [Decimal("0.1")], "trades": [2]}, index=[start]
                ),
            ),
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                return_value={"data": [fill(start)], "hasMore": False},
            ) as request,
        ):
            api(symbol, start, end)
            saved = TradeData.objects.get(symbol=symbol)
            self.assertFalse(saved.ok)
            self.assertEqual(saved.json_data["candle"]["ticks"], 1)
            request.return_value = {
                "data": [
                    fill(
                        start + timedelta(seconds=1),
                        base="0",
                        quote="0",
                        signature="zero-fill",
                    ),
                    fill(start),
                ],
                "hasMore": False,
            }
            api(symbol, start, end, retry=True)
            self.assertEqual(request.call_count, 2)
            saved = TradeData.objects.get(symbol=symbol)
            self.assertTrue(saved.ok)
            self.assertEqual(saved.json_data["candle"]["ticks"], 2)
            self.assertEqual(len(saved.get_data_frame("raw_data")), 2)

    def test_recent_zero_quantity_fill_is_collected_without_explicit_zero_count(self):
        for count in (1, None):
            with self.subTest(count=count):
                start = datetime(2026, 9, 23, tzinfo=UTC)
                end = start + timedelta(minutes=1)
                symbol = Symbol.objects.create(
                    exchange=Exchange.PHOENIX,
                    api_symbol="BTC",
                    symbol_type=SymbolType.PERPETUAL,
                    save_raw=True,
                )
                with (
                    patch(
                        "quant_tick.controllers.rest.get_current_time",
                        return_value=start + timedelta(minutes=20),
                    ),
                    patch(
                        "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                        return_value=pd.DataFrame(
                            {"notional": [Decimal(0)], "trades": [count]}, index=[start]
                        ),
                    ),
                    patch(
                        "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                        return_value={
                            "data": [fill(start, base="0", quote="0")],
                            "hasMore": False,
                        },
                    ) as request,
                ):
                    api(symbol, start, end)
                    request.assert_called_once()
                    for retry in (False, True):
                        api(symbol, start, end, retry=retry)
                        saved = TradeData.objects.get(symbol=symbol)
                        self.assertIs(saved.ok, None if count is None else True)
                        self.assertEqual(saved.json_data["candle"]["ticks"], 1)
                        self.assertEqual(
                            saved.get_data_frame("raw_data").price.tolist(),
                            [Decimal(1000)],
                        )

    def test_boolean_fill_numbers_cannot_replace_numeric_observations(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=True,
        )
        row = fill(start)
        reference = pd.DataFrame(
            {"notional": [Decimal("0.2")], "trades": [1]}, index=[start]
        )
        with (
            patch(
                "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                return_value=reference,
            ),
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                return_value={"data": [row], "hasMore": False},
            ),
        ):
            api(symbol, start, end, retry=True)
            before = list(TradeData.objects.filter(symbol=symbol).values())
            for key in ("price", "baseQty", "quoteQty"):
                for boolean in (False, True):
                    with self.subTest(key=key, boolean=boolean):
                        old = row[key]
                        row[key] = boolean
                        with self.assertRaisesRegex(ValueError, "Boolean"):
                            api(symbol, start, end, retry=True)
                        row[key] = old
                        self.assertEqual(
                            list(TradeData.objects.filter(symbol=symbol).values()),
                            before,
                        )
                        self.assertEqual(
                            TradeData.objects.get(symbol=symbol)
                            .get_data_frame("raw_data")
                            .price.tolist(),
                            [Decimal(1000)],
                        )
            row["price"] = 0
            reference["notional"] = Decimal("0.1")
            api(symbol, start, end, retry=True)
            self.assertEqual(
                TradeData.objects.get(symbol=symbol)
                .get_data_frame("raw_data")
                .price.tolist(),
                [Decimal(0)],
            )

    def test_collection_preserves_reported_prices_and_signed_quantities(self):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=True,
        )
        rows = [
            fill(start + timedelta(seconds=index), base=base, quote=quote)
            | {"price": price}
            for index, (base, quote, price) in enumerate(
                (("-0.1", "-100", "-1"), ("0.1", "100", "0"), ("0", "0", "0"))
            )
        ]
        with (
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                return_value={"data": list(reversed(rows)), "hasMore": False},
            ),
            patch(
                "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                return_value=pd.DataFrame(
                    {"notional": [Decimal("0.2")], "trades": [3]}, index=[start]
                ),
            ),
        ):
            api(symbol, start, end)
        saved = TradeData.objects.get(symbol=symbol)
        self.assertTrue(saved.ok)
        raw = saved.get_data_frame("raw_data")
        self.assertEqual(raw.price.tolist(), [Decimal(row["price"]) for row in rows])
        self.assertEqual(
            raw.notional.tolist(), [abs(Decimal(row["baseQty"])) for row in rows]
        )
        self.assertEqual(
            raw.volume.tolist(), [abs(Decimal(row["quoteQty"])) for row in rows]
        )
        self.assertEqual(raw.tickRule.tolist(), [-1, 1, -1])

    def test_backfill_crosses_empty_hours_and_stops_after_older_history_is_empty(self):
        start = datetime(2025, 11, 18, tzinfo=UTC)
        end = start + timedelta(hours=8)
        trades = [fill(start + timedelta(hours=hour, seconds=10)) for hour in (5, 2)]
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=True,
        )

        def trade_response(path, params):
            self.assertEqual(path, "/v1/trades/BTC/fills")
            rows = [
                row
                for row in trades
                if params["startTime"]
                <= int(datetime.fromisoformat(row["timestamp"]).timestamp() * 1000)
                < params["endTime"]
            ]
            return {
                "data": rows[: params["limit"]],
                "hasMore": len(rows) > params["limit"],
                "nextCursor": "older",
            }

        def candles(api_symbol, timestamp_from, timestamp_to):
            frame = pd.DataFrame(
                {"notional": Decimal(0), "trades": 0},
                index=pd.date_range(
                    timestamp_from, timestamp_to, freq="min", inclusive="left"
                ),
            )
            for row in trades:
                timestamp = pd.Timestamp(row["timestamp"]).floor("min")
                if timestamp in frame.index:
                    frame.loc[timestamp, "notional"] += abs(Decimal(row["baseQty"]))
                    frame.loc[timestamp, "trades"] += 1
            return frame

        with (
            patch(
                "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                side_effect=candles,
            ) as candle_api,
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                side_effect=trade_response,
            ) as response,
        ):
            api(symbol, start, end)

        self.assertEqual(
            [item.args[1] for item in candle_api.call_args_list],
            [start + timedelta(hours=hour) for hour in range(7, 0, -1)],
        )
        probes = [
            item.args[1]
            for item in response.call_args_list
            if item.args[1]["limit"] == 1
        ]
        self.assertEqual(
            probes,
            [
                {
                    "startTime": 0,
                    "endTime": int((start + timedelta(hours=hour)).timestamp() * 1000),
                    "limit": 1,
                }
                for hour in (7, 6, 4, 3, 1)
            ],
        )
        partitions = TradeData.objects.filter(symbol=symbol)
        self.assertEqual(partitions.count(), 7)
        self.assertFalse(partitions.exclude(ok=True).exists())
        self.assertEqual(
            sum(
                (partition.json_data or {}).get("candle", {}).get("notional", 0)
                for partition in partitions
            ),
            Decimal("0.2"),
        )

    def test_empty_bounded_range_preserves_partitions_when_older_history_exists(self):
        start = datetime(2025, 11, 18, tzinfo=UTC)
        end = start + timedelta(hours=3)
        earlier = fill(start - timedelta(seconds=1))
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        candles = pd.DataFrame(
            {"notional": Decimal(0)},
            index=pd.date_range(start, end, freq="min", inclusive="left"),
        )

        def trade_response(path, params):
            return {
                "data": [earlier] if params["startTime"] == 0 else [],
                "hasMore": False,
            }

        with (
            patch(
                "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                return_value=candles,
            ),
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                side_effect=trade_response,
            ),
        ):
            api(symbol, start, end)

        partitions = TradeData.objects.filter(symbol=symbol)
        self.assertEqual(partitions.count(), 3)
        self.assertEqual(partitions.filter(ok=None).count(), 3)

    def test_retry_scans_all_requested_empty_partitions(self):
        start = datetime(2025, 11, 18, tzinfo=UTC)
        end = start + timedelta(hours=3)
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
        )
        for retry in (True, RETRY_INDETERMINATE):
            with (
                self.subTest(retry=retry),
                patch(
                    "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                    return_value=pd.DataFrame([]),
                ),
                patch(
                    "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                    return_value={"data": [], "hasMore": False},
                ) as response,
            ):
                api(symbol, start, end, retry=retry)
            self.assertEqual(response.call_count, 3)
            self.assertTrue(
                all(item.args[1]["limit"] == 1000 for item in response.call_args_list)
            )

    def test_collection_preserves_same_transaction_fills_across_start_boundary_pages(
        self,
    ):
        start = datetime(2026, 9, 23, tzinfo=UTC)
        end = start + timedelta(minutes=1)
        symbol = Symbol.objects.create(
            exchange=Exchange.PHOENIX,
            api_symbol="BTC",
            symbol_type=SymbolType.PERPETUAL,
            save_raw=True,
            save_aggregated=True,
        )
        candles = pd.DataFrame(
            {"notional": [Decimal("0.3")], "trades": [3]}, index=[start]
        )
        with (
            patch(
                "quant_tick.controllers.rest.TradeDataIterator.iter_all",
                return_value=[(start, end)],
            ),
            patch(
                "quant_tick.exchanges.phoenix.controllers.phoenix_candles",
                return_value=candles,
            ),
            patch(
                "quant_tick.exchanges.phoenix.trades.get_phoenix_response",
                side_effect=[
                    {
                        "data": [fill(start, base="-0.1", quote="100"), fill(start)],
                        "hasMore": True,
                        "nextCursor": "next",
                    },
                    {"data": [fill(start)], "hasMore": False},
                ],
            ) as response,
        ):
            api(symbol, start, end)

        self.assertEqual(response.call_count, 2)
        first_params, next_params = [item.args[1] for item in response.call_args_list]
        self.assertEqual(next_params, first_params | {"cursor": "next"})
        self.assertEqual(first_params["startTime"], int(start.timestamp() * 1000))
        self.assertEqual(first_params["endTime"], int(end.timestamp() * 1000))
        partition = TradeData.objects.get(symbol=symbol)
        self.assertTrue(partition.ok)
        raw = partition.get_data_frame("raw_data")
        self.assertEqual(len(raw), 3)
        self.assertEqual(raw.tickRule.tolist(), [1, 1, -1])
        self.assertEqual(raw.notional.sum(), Decimal("0.3"))
        self.assertEqual(raw.volume.sum(), Decimal(300))
