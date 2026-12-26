from datetime import timedelta
from decimal import Decimal
from enum import Enum, auto
from typing import Literal

from django.db import models
from django.utils.translation import gettext_lazy as _

ZERO = Decimal(0)
ONE = Decimal(1)
MAX_CALLBACK_CANDLE_GAP = timedelta(hours=1)

RETRY_INDETERMINATE = "indeterminate"
type TradeDataRetry = bool | Literal["indeterminate"]


# Similar to BigQuery BigNumeric
# https://cloud.google.com/bigquery/docs/reference/standard-sql/data-types#decimal_types
NUMERIC_PRECISION = 76  # 76.6
NUMERIC_SCALE = 38


class Exchange(models.TextChoices):
    """Supported exchange identifiers."""

    BINANCE = "binance", "Binance"
    BINANCE_FUTURES = "binance-futures", "Binance Futures"
    BITFINEX = "bitfinex", "Bitfinex"
    BITMEX = "bitmex", "BitMEX"
    BYBIT = "bybit", "Bybit"
    BYBIT_LINEAR = "bybit-linear", "Bybit Linear"
    BYBIT_INVERSE = "bybit-inverse", "Bybit Inverse"
    COINBASE = "coinbase", "Coinbase"
    DERIBIT = "deribit", "Deribit"
    HYPERLIQUID = "hyperliquid", "Hyperliquid"
    PHOENIX = "phoenix", "Phoenix"


class SymbolType(models.TextChoices):
    """Supported exchange instrument types."""

    SPOT = "spot", "Spot"
    PERPETUAL = "perpetual", "Perpetual"


class TaskType(models.TextChoices):
    """Kinds of scheduled tasks tracked in TaskState."""

    AGGREGATE_TRADES = "aggregate_trades", "Aggregate trades"
    AGGREGATE_CANDLES = "aggregate_candles", "Aggregate candles"
    FETCH_FUNDING = "fetch_funding", "Fetch funding"
    FETCH_EXCHANGE_CANDLES = "fetch_exchange_candles", "Fetch exchange candles"
    FETCH_PERPETUAL_STATS = "fetch_perpetual_stats", "Fetch perpetual statistics"
    COMPACT = "compact", "Compact"


class CheckpointType(models.TextChoices):
    PHOENIX_POSITIONS = "phoenix_positions", "Phoenix positions"
    PHOENIX_SNAPSHOT = "phoenix_snapshot", "Phoenix snapshot"
    LIQUIDATION_EXPOSURE = "liquidation_exposure", "Liquidation exposure"
    PHOENIX_RISK_PARAMETERS = "phoenix_risk_parameters", "Phoenix risk parameters"


class PartitionAction(Enum):
    AGGREGATE = auto()
    CHECKPOINT = auto()
    SKIP = auto()


class SampleType(models.TextChoices):
    """Sampling inputs for non-time-based candles."""

    VOLUME = "volume", _("volume")
    NOTIONAL = "notional", _("notional")
    TICK = "ticks", _("tick")  # Pluralized to match data frame.


class Frequency(models.IntegerChoices):
    """Trade-data frequencies in minutes."""

    MINUTE = 1, _("minute").capitalize()
    HOUR = 60, _("hour").capitalize()
    DAY = 1440, _("day").capitalize()
    WEEK = 10080, _("week").capitalize()


class FileData(models.TextChoices):
    """TradeData parquet file fields."""

    RAW = "raw_data", _("raw")
    AGGREGATED = "aggregated_data", _("aggregated")
    FILTERED = "filtered_data", _("filtered")
