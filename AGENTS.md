# Working on this project

## Data access

- Never read, inspect, source, or print `.env` files or application environment
  variables without explicit user authorization. This includes extracting
  individual non-secret configuration values. Use example configuration files
  and fictional values instead.

## Local checks

- Run `ruff check .` at the repository root.
- Run the Django suite with `cd demo && python manage.py test quant_tick`.
  Use SQLite routinely. Production uses PostgreSQL, so check database-specific
  behavior such as row locking and server-side cursors on local PostgreSQL.
- Prefer strengthening existing tests. Cover production paths, domain rules and
  specific regressions. Rewrite or remove misleading or redundant cases.
- Run `cd demo && invoke --list` to see the tasks in [demo/tasks.py](demo/tasks.py),
  including `makemigrations` and `migrate`.

## Where to start

The reusable app lives in `quant_tick/`. The Django project and deployment tools
live in `demo/`.

| Task | Start here |
| --- | --- |
| Collect trades | [Exchange dispatch](quant_tick/exchanges/api.py), [missing intervals](quant_tick/controllers/iterators.py), [REST and WebSocket](quant_tick/controllers/rest.py), [archives](quant_tick/controllers/s3.py) |
| Write trades and invalidate candles | [TradeData.write](quant_tick/models/trades.py) and [candle invalidation](quant_tick/controllers/candle_invalidation.py) |
| Build or resume candles | [CandleAggregator](quant_tick/controllers/candles.py), [candle types](quant_tick/models/candle_types/) and [aggregation functions](quant_tick/lib/candles.py) |
| Compact or clean up storage | [Storage operations](quant_tick/storage.py), [trade compaction](quant_tick/services/trade_compaction.py) and [coverage checks](quant_tick/services/trade_coverage.py) |

## Market data

- Use `Decimal` for financial calculations. `notional` is physical quantity and
  `volume` is quote value.
- Preserve venue prices, quantities, funding rates and timestamps in their
  documented units, including zero, negative or contradictory values. Additional
  data-quality filters require an explicit request.
- Preserve fills with zero base and quote quantities for venue validation.
  Keep them separate from executions in stored groups and exclude them from
  trade-derived candles.
- Verify [trade timestamp precision](NOTES.md) against raw venue responses
  when investigating timestamp mismatches during compaction.
- Preserve source order and distinct trades with equal timestamps. Sort or
  deduplicate only for known venue ordering or duplication issues.
- Report inconsistent OHLC to Sentry once per affected native fetch if the high
  is below the low or the open or close falls outside that range. Keep the
  reported values and continue even if the notification fails.
- Validate response structure and required fields. An API error, decoding
  failure or incomplete fetch must never become an empty success that permits
  deletion of stored history.
- Review decoding, market selection, pagination, fetch bounds, aggregation and
  storage. Demonstrate a project error before treating unusual venue data as a bug.
- Check derived data and reconstructed state against venue inputs. Resampling,
  compaction, cleanup and retries must preserve the observations and coverage
  they claim to replace.

### Comparing Hyperliquid and Phoenix perpetual statistics

- Compare base quantities using `single_open_interest`. The
  [Hyperliquid collector](quant_tick/exchanges/quicknode/market_history.py)
  sums both sides in `open_interest`. [Phoenix](quant_tick/exchanges/phoenix/market_history.py)
  reports one side. Check `open_interest_basis` before comparing raw values.
- The row timestamp labels the start of the hour. Align position shares,
  account ratios and size tiers using `cohort_timestamp`. Hyperliquid samples
  at the opening funding settlement and values positions at the preceding
  trade price. [Phoenix replay](quant_tick/exchanges/phoenix/history.py)
  samples at hour end and uses the hourly mark. For a 12:00 row the Phoenix
  cohort is available at 13:00 at the earliest. In research, wait until
  the observation is available before using it in a decision.
- With QuickNode history, `perpetual_stats` estimates
  [liquidation exposure](quant_tick/exchanges/liquidation_exposure.py) for
  Phoenix perpetuals and USDC-collateralized Hyperliquid perpetuals. Only the
  collected market's mark price moves in the cumulative 1–5% scenarios.
  Check coverage in `json_data["liquidation_exposure"]`, base units and collateral
  assumptions. Each estimate records `target_symbol` and the venue identifier,
  `target_asset_id` on Phoenix or `target_clearinghouse` on Hyperliquid.
  [Hyperliquid](quant_tick/exchanges/quicknode/liquidation.py)
  uses archived margin data for selected accounts. Keep the native calculation
  on the target's clearinghouse and the shared calculation across USDC markets.
  [Phoenix](quant_tick/exchanges/phoenix/liquidation_history.py) reconstructs
  portfolios without spot collateral or resting-order reserves. Match asset
  IDs when available to avoid mixing market listings.
- Compare backstop transfers and ADL by event count and base quantity.
  [Hyperliquid](quant_tick/exchanges/quicknode/flows.py) also reports quote
  values at event prices. [Phoenix](quant_tick/exchanges/phoenix/positioning.py)
  leaves those values unavailable.

Treat missing fields as unknown. Ordinary collection skips complete historical
rows when new optional metrics are added. It keeps current-version liquidation
estimates even when Phoenix marks missing inputs as `retryable`. An explicit
[statistics retry](quant_tick/exchanges/perpetual_stats.py) recalculates eligible
estimates and can consume additional credits.

### WebSocket collection

Apply the same rules to live messages and reconnect recovery. Preserve unusual
venue values through normalization. Check for decoding errors, missing fields,
gaps and duplicate events separately.

Trace a disputed fill from the venue message through the `go-quant-tick`
exchange adapter, `quanttick/pipeline.go`, `quanttick/websocket_data_merge.go`
and `quanttick/websocket_data_store.go` into Django's
[WebSocketData](quant_tick/models/websocket.py) and
[trade collector](quant_tick/controllers/rest.py). The Go writer rebuilds
filtered trades from aggregates before saving the minute. When both are
available, compare the sum of aggregate `ticks` with the sum of filtered
`totalTicks`. Both can agree even if the collector missed a venue event.

A hand-built database row tests Django's response to that input. Before
classifying a mismatch as a production bug, show how a supported collection
path can produce it, using code, a replay or a captured example.

## Configuration

User-configured `Symbol` and `Candle` settings stay fixed after creation. These
include identity, date bounds, storage modes, filters, source, window, threshold
and adaptive parameters. Only support in-place changes, including refresh or
migration logic, on explicit request.

Operational flags such as `is_active`, exchange metadata and checkpoints can
change. Backfills, corrections and retries with different command dates remain
supported.

## Trade collection and repairs

Trade collection and candle generation are best effort. `TradeData.ok` guides
diagnostics and retries. Use available trades for initial candles, appends,
warmups and rebuilding regardless of validation status. That status alone must
never trigger a candle error or backoff.

The [trade iterator](quant_tick/controllers/iterators.py) fills gaps in every mode.

| `trades` option | Existing partitions eligible for refetch |
| --- | --- |
| Neither flag | None |
| `--retry` | Failed validation (`ok=False`) |
| `--retry-indeterminate` | Failed or unverified (`ok=False` or `ok=None`) |

Use the [GCP workflow](demo/tasks.py) as the supported scheduling model.
It fans out by market. The [scheduled collector](quant_tick/views/aggregate_trades.py)
processes configurations for one exchange and API symbol sequentially under
one task lease. For each configuration it retries failed and unverified
partitions overlapping the latest hour, then fills gaps over the seven-day
lookback starting at UTC midnight. A transport timeout or unavailable archive
during the retry should leave the original in place and allow gap collection
to proceed under the lease. During a callback window, collect and notify on
every run but compact only after the final retry. Outside the window or
without callbacks, compact after collection. Trade compaction excludes the
most recent two hours.

Run manual collection, retries, compaction and cleanup sequentially for the
same data, including with respect to scheduled jobs. Preserve task leases,
storage locks, atomic replacements and rollback. Assess rollout blockers against
the supported workflow. Independent writer stress tests are defensive checks.
Expand concurrency support only for a demonstrated operational requirement.

For every collector, a planned gap must still be empty and a planned replacement
must still match its original rows under the symbol storage lock. Skip a
conflicting write before invalidating candles or touching files, regardless of
validation status. Keep unrelated work moving. Use database metadata for this
check. A later pass in the same call may improve its own unverified minute.

The manual `trades` command requires the entire affected hour or day for
compacted retries. For rolling [trade retries](quant_tick/services/trade_retries.py),
the window selects which partitions to inspect. Recheck the entire closed
hour or day against fresh minute candles even when only part of it overlaps.
Keep new gap collection within the requested range. A match updates only
`ok`. For every supported market, repair only failed minutes and atomically
replace the same hour or day after the merged files validate. A daily archive
or trade-ID page can span many good minutes. Discard those incoming minutes
and retain the saved observations. Hyperliquid prefers retained WebSocket
minutes and uses QuickNode for remaining gaps when configured. Summary-only
history and incomplete storage layouts still require the regular collector.
Preserve these partitions when only part of their interval is requested.

For Binance and Bybit retries, share the fresh candle range and one streamed
archive per symbol and UTC date across gaps and compacted repairs. Keep
compacted hours under selective repair out of the gap and follow-up passes,
even when the reference is incomplete. Recheck gaps after a WebSocket write.
Finish reading and closing the archive before committing any of its trades.

Never replace a populated minute with an empty retry, even if exchange candles
report zero trades. Keep the original data and verdict. Report missing populated
minutes to Sentry once per symbol per collection call, including the unresolved
count and an example UTC minute. Exclude minutes successfully restored by a
later pass. Reporting failures must not interrupt collection.
Gaps, previously empty minutes and unavailable downloads do not trigger this alert.

Compaction does not require every source row to have `ok=True`.

Use the trade collector or writer for repairs. Direct edits to files or database
rows bypass invalidation and require an explicit candle retry.

## Candle recovery

- Each trade partition write shares a transaction with its cache invalidation.
  A failure restores that partition's prior rows and caches. Earlier partitions
  may already have committed.
- When a trade insert or replacement affects processed history, the writer
  removes dependent candles and rolls back to the preceding usable checkpoint.
  If none survives, retain the initial state and original start. Preserve later
  independent fixed windows. Threshold candles depend on earlier running totals.
- Commands and callbacks resume ordinary aggregation from stored trades.
  Regeneration can start before the command range. Invalidation never fetches
  venue data. Do not add persistent rebuild flags, separate repair paths or
  validation gates.
- Explicit candle retries prepare replacement output before deleting saved rows.
  Ordinary appends checkpoint progress. Respect the caller's gap allowance and
  recheck concurrent changes before writing.
- When a checkpoint or trade input changes during scheduled aggregation, retry
  that series once from fresh state under the same lease. A second conflict
  defers only that series to the next run without backoff. Keep manual
  conflicts visible to the caller.
- Reuse cached totals on appends and content-preserving compaction. Avoid
  partition fingerprints, duplicate source histories and general replay. Limit
  compatibility to deployed checkpoint formats. A bounded read may recover a
  missing calculation field.

Adaptive candles require their configured warmup and a positive threshold.
Correcting warmup data invalidates dependent output. A yearly `cache_reset`
restarts running totals on January 1 without replaying the prior year. The
moving average can still use prior-year summaries within its lookback.

Before upgrading, backfill missing adaptive checkpoint `history_from` values
from the original requested start. A skipped warmup can make the first
checkpoint too late to infer that start.

## Code style

- Keep code concise, imports at the top and names distinct. Avoid shadowing,
  unnecessary intermediates and function calls inside f-strings. Use clear
  abbreviations consistently, such as `df` and `cfg`.

## Documentation ownership

- Keep [README.md](README.md) a short overview of what this project does,
  how to get started and where to find details. Update it only when that
  overview changes. Keep collection and release safeguards here, command
  options in `--help` and admin instructions on the relevant screen.
- Use source and tests directly. Avoid separate engineering guides, module
  catalogs and test inventories.
- Document current behavior and its rationale. Remove transition instructions
  once the transition is complete.
- Document each contract once. Use module docstrings for responsibilities
  and state ownership, function or class docstrings for caller-visible behavior
  and inline comments for non-obvious decisions and ordering constraints.
  Show failure sequences in tests.
- Update the owning code and affected instructions together. Resolve
  contradictions before editing and preserve behavior during cleanup.
- Keep documentation self-contained and omit references to downstream projects.
- In comments and docstrings, prefer "this project" and reserve the package name
  for commands and identifiers.
