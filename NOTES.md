Example tick data
-----------------

| uid (1) | timestamp          | nanoseconds (2) | price (3) | volume (3) | notional (3) | tickRule (4) |
|---------|--------------------|-----------------|-----------|------------|--------------|--------------|
| ...     | ...00:27:17.367156 | 0               | 456.98    | 2000       | 4.3765591... | -1           |
| ...     | ...00:44:59.302471 | 0               | 457.1     | 1000       | 2.1877050... | 1            |
| ...     | ...00:44:59.302471 | 0               | 457.11    | 2000       | 4.3753144... | 1            |

Note:

1. UID
* Some exchanges use integer IDs, others UUIDs.

2. Nanoseconds

   Python `datetime` keeps six fractional digits. The Bybit derivatives archive
   and Deribit `starbase_timestamp` parsers split `.123456789` into `.123456`
   in `timestamp` and `789` in `nanoseconds`.

   On 2026-12-12 we sampled 9,000 recent and historical
   [Coinbase Exchange trades](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-trades)
   across BTC-USD, ETH-USD and SOL-USD. None had more than six fractional digits.

   A synthetic first trade with `.123456789` in `timestamp` can block
   compaction. Parquet keeps all nine digits while
   the [JSON decoder](quant_tick/models/base.py) reads the summary back as a
   Python `datetime`. The [coverage check](quant_tick/services/trade_coverage.py)
   detects the mismatch and keeps the original files.

3. Price, volume, and notional
* `django-quant-tick` stores decimals with `max_digits=76` and `decimal_places=38`, similar to BigQuery's [BIGNUMERIC](https://cloud.google.com/bigquery/docs/reference/standard-sql/data-types#decimal_types) type. Some exchange REST APIs return floats rather than strings, which can be an issue when parsing to `Decimal`. Such exchanges include Bitfinex and Bybit. For those exchanges, response is loaded with `json.loads(response.read(), parse_float=Decimal))`.

4. Tick rule
* Plus ticks and zero plus ticks have tick rule 1, minus ticks and zero minus ticks have tick rule -1.
