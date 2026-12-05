from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from django.test import SimpleTestCase

from quant_tick.constants import Exchange
from quant_tick.exchanges.api import candles_api
from quant_tick.exchanges.coinbase.candles import (
    coinbase_candles,
    fetch_coinbase_candles,
    get_coinbase_fetch_granularity,
)


class CoinbaseCandleTest(SimpleTestCase):
    def test_get_coinbase_fetch_granularity_uses_hourly_fetch_for_2h(self):
        target_minutes, fetch_granularity = get_coinbase_fetch_granularity("2h")

        self.assertEqual(target_minutes, 120)
        self.assertEqual(fetch_granularity, 3600)

    def test_get_coinbase_fetch_granularity_has_6h(self):
        target_minutes, fetch_granularity = get_coinbase_fetch_granularity("6h")

        self.assertEqual(target_minutes, 360)
        self.assertEqual(fetch_granularity, 21600)

    def test_coinbase_candles_resamples_to_requested_2h_resolution(self):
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
            "quant_tick.exchanges.coinbase.candles.fetch_coinbase_candles",
            return_value=source_candles,
        ) as fetch:
            result = coinbase_candles(
                "BTC-USD",
                timestamp_from,
                timestamp_to,
                resolution="2h",
            )

        fetch.assert_called_once_with(
            "BTC-USD",
            timestamp_from,
            timestamp_to,
            granularity=3600,
            log_format=None,
        )
        self.assertEqual(list(result.index), [timestamp_from])
        candle = result.iloc[0]
        self.assertEqual(candle.open, Decimal(1))
        self.assertEqual(candle.high, Decimal(12))
        self.assertEqual(candle.low, Decimal(0))
        self.assertEqual(candle.close, Decimal(3))
        self.assertEqual(candle.notional, Decimal(20))

    def test_fetch_visits_older_windows_after_sparse_or_empty_pages(self):
        start = datetime(2026, 4, 1, tzinfo=UTC)
        end = start + pd.Timedelta("15h")
        rows = [[int(start.timestamp()), "0", "1", "0.5", "0.75", "5"]]
        recent = [
            [int((end - pd.Timedelta("2min")).timestamp()), "0", "4", "3", "3.5", "12"]
        ]
        with (
            patch(
                "quant_tick.exchanges.coinbase.candles.get_coinbase_api_response",
                side_effect=[recent, [], rows],
            ) as request,
            patch("quant_tick.exchanges.coinbase.candles.MIN_ELAPSED_PER_REQUEST", 0),
        ):
            result = fetch_coinbase_candles("BTC-USD", start, end, granularity=60)
        self.assertEqual(list(result.index), [start, end - pd.Timedelta("2min")])
        self.assertEqual(result.notional.tolist(), [Decimal(5), Decimal(12)])
        self.assertEqual(
            [
                (call.kwargs["timestamp_from"], call.kwargs["pagination_id"])
                for call in request.call_args_list
            ],
            [
                (start + pd.Timedelta(hours=hour), start + pd.Timedelta(hours=hour + 5))
                for hour in (10, 5, 0)
            ],
        )

    def test_candles_api_passes_resolution_to_coinbase(self):
        symbol = SimpleNamespace(exchange=Exchange.COINBASE, api_symbol="BTC-USD")
        timestamp_from = datetime(2026, 4, 1, tzinfo=UTC)
        timestamp_to = datetime(2026, 4, 2, tzinfo=UTC)
        expected = pd.DataFrame([])

        with patch(
            "quant_tick.exchanges.api.coinbase_candles",
            return_value=expected,
        ) as mocked:
            result = candles_api(
                symbol,
                timestamp_from,
                timestamp_to,
                resolution="2h",
            )

        mocked.assert_called_once_with(
            "BTC-USD",
            timestamp_from=timestamp_from,
            timestamp_to=timestamp_to,
            resolution="2h",
        )
        self.assertTrue(result.equals(expected))
