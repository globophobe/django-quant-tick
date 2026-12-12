# What?

Django Quant Tick aggregates candlesticks from high frequency tick data.

# Why?

Tick data is preferable for analyzing financial markets. Candlesticks aggregated by `django-quant-tick` are equally informationally dense. Such candles can be useful for analyzing financial markets. As an example, refer to ["Low-Frequency Traders in a High-Frequency World: A Survival Guide"](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2150876) and ["The Volume Clock: Insights into the High Frequency Paradigm"](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2034858). Lopez de Prado recommends volume candlesticks, however they are are computationally expensive to generate.

Tick data may be downloaded raw, or optionally aggregated. Aggregation can save disk space, and may increase information. There are 2 complementary aggregations. The first is by equal symbol, timestamp, nanoseconds and tick rule. The second is by filtering significant trades, for example at least $1000.

By aggregating and filtering raw tick data, volume candlesticks can be computed faster, with little loss in precision.

1. First tick data may be aggregated by equal symbol, timestamp, nanoseconds and tick rule. Aggregating trades in this way can increase information, as they are either orders of size or stop loss cascades. As well, the number of rows can be reduced by 30-50%

2. By filtering aggregated rows, for example only writing a row when an aggregated trade is greater than `significant_trade_filter >= 1000`, the number of rows can be reduced more.

3. Clustering trades by trade direction, such that a row is created only if the tick rule changes, may further reduce the number of rows.


# How?

Whenever possible, data is downloaded from the exchange's AWS S3 repositories. Otherwise, it is downloaded using their REST APIs. 

A database, preferably PostgreSQL, is required. Data is saved to the database after aggregation and filtering. 

Candles are aggregated at 1 minute intervals, and validated with the exchange's historical candle API.

Collection and candle generation are best effort. Failed or unavailable trade
validation remains recorded for diagnostics and later retries; it does not block
candle generation or rebuilding from the available trades. Later trade corrections
rebuild those candles again. Failed trade writes roll back their cache invalidation; explicit candle retries
prepare their replacement before deleting saved output.

Trade inserts and replacements directly discard affected candle output and cached
progress in the same database transaction. The preceding usable checkpoint remains;
the next command or callback resumes normal generation from there using stored
trades. If the first checkpoint is affected, an empty initial checkpoint preserves
the series start. There is no persistent rebuild request or separate repair mode.

Recent automatic trade retries keep their existing one-hour fetch window. Historical
commands use their requested dates; invalidation adds no historical venue requests.
Adaptive candles retain their configured moving-average lookback. Yearly
`cache_reset` starts a fresh running candle on January 1 without rebuilding the
previous year. Adaptive thresholds can still use preceding-year summaries within
that existing lookback.

Use the trade collector for repairs. Editing stored files or database rows directly
requires an explicit candle retry. User-configured symbol and candle settings stay
fixed after creation in the supported workflow.

[Notes](https://github.com/globophobe/django-quant-tick/blob/main/NOTES.md).

Supported exchanges
-------------------

✅ Binance REST API, and [Binance Market Data](https://data.binance.vision/)

✅ Bitfinex REST API

✅ Bybit [S3](https://public.bybit.com/trading/)

✅ Coinbase REST API

✅ Deribit REST API

✅ Hyperliquid REST API, and optional QuickNode history

✅ Phoenix perpetuals REST API, and optional QuickNode history

QuickNode supplies historical trades and perpetual statistics for Hyperliquid,
and portfolio reconstruction for Phoenix.

Installation
------------

Requires Python 3.12 or later.

For convenience, `django-quant-tick` can be installed from PyPI:

```
pip install django-quant-tick
```

Deployment
----------

For deployment, there are Dockerfiles. As well, there are invoke tasks for deployment to Google Cloud Run. Just as easily, the demo could be deployed to a VPS or AWS.

If using Google Cloud, it is recommended to use the Cloud SQL Auth proxy, and run the management commands to collect data from your local machine. Django Quant Tick will upload the trade data to the cloud.

```
cd demo
invoke start-proxy
python proxy.py trades
```

Then, configure a Cloud Workflow to collect data in the cloud. There is an example workflow in the [invoke tasks](https://github.com/globophobe/django-quant-tick/blob/main/demo/tasks.py).

Environment
-----------

To use the scripts or deploy to Google Cloud, rename `.env.sample` to `.env`, and add the required settings.
