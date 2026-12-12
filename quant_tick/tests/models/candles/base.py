from decimal import Decimal
from io import StringIO
from unittest.mock import patch

import pandas as pd
from django.core.management import call_command
from django.test import TestCase, override_settings

from quant_tick.constants import FileData
from quant_tick.models import CandleData, TradeData
from quant_tick.services.aggregate_candles import aggregate_candle_data
from quant_tick.tests.base import BaseSymbolTest

DAY = pd.Timestamp("2026-01-05T00:00Z")
HOUR, MINUTE = pd.Timedelta("1h"), pd.Timedelta("1min")


def ticks(prices, *, start=DAY, offsets=None, side=1):
    offsets = range(len(prices)) if offsets is None else offsets
    return pd.DataFrame(
        [
            {
                "uid": str(i + 1),
                "timestamp": start + pd.Timedelta(seconds=offset),
                "nanoseconds": 0,
                "price": Decimal(price),
                "volume": Decimal(price),
                "notional": Decimal(1),
                "tickRule": side,
            }
            for i, (price, offset) in enumerate(zip(prices, offsets, strict=True))
        ]
    )


def write(symbol, start, span, frame):
    reference = frame.groupby(frame.timestamp.dt.floor("min")).agg(
        notional=("notional", "sum"), volume=("volume", "sum"), trades=("uid", "count")
    )
    (row,) = TradeData.write(symbol, start, start + span, reference, raw_trades=frame)
    row.refresh_from_db()
    return row


def collect_derived(candle, start, end, *, retry=False):
    call_command(
        "candles",
        code_name=[candle.code_name],
        date_from=start.strftime("%Y-%m-%d"),
        time_from=start.strftime("%H:%M"),
        date_to=end.strftime("%Y-%m-%d"),
        time_to=end.strftime("%H:%M"),
        retry=retry,
        stdout=StringIO(),
    )


@override_settings(
    STORAGES={"default": {"BACKEND": "django.core.files.storage.InMemoryStorage"}}
)
class CandleCheckpointTestCase(BaseSymbolTest, TestCase):
    def model(self, cls, **fields):
        sym = self.get_symbol(save_raw=True)
        return (
            sym,
            cls.objects.create(
                symbol=sym, json_data=dict(source_data=FileData.RAW, **fields)
            ),
        )

    def state(self, c):
        return list(
            CandleData.objects.filter(candle=c)
            .order_by("timestamp", "pk")
            .values_list("timestamp", "ticks", "open", "high", "close")
        )

    def callback(self, symbol, end):
        with patch(
            "quant_tick.services.aggregate_candles.get_current_time", return_value=end
        ):
            result = aggregate_candle_data(
                [{"exchange": symbol.exchange, "api_symbol": symbol.api_symbol}]
            )
        self.assertTrue(result["ok"])
