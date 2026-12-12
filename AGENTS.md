## Commands

- Run tests with `cd demo && python manage.py test quant_tick`.
- Run `ruff check .` to lint.
- Project tasks live in `demo/tasks.py`; use `cd demo && invoke --list` to inspect them.
- Common task shortcuts:
  - `cd demo && invoke coverage`
  - `cd demo && invoke makemigrations`
  - `cd demo && invoke migrate`
  - `cd demo && invoke format`

## Testing Policy

- Use SQLite for routine tests. Production runs on PostgreSQL, so use local PostgreSQL for focused checks of database-specific behavior such as row locking and server-side cursors.
- Prefer strengthening or correcting existing tests over adding new ones.
- Do not preserve misleading legacy tests; rename, rewrite, or remove them.
- Focus tests on production paths, domain invariants, and specific regressions.
- Avoid broad, redundant, or low-value coverage.

## Project Structure

- `demo/` is the thin Django project and deployment harness.
- `quant_tick/` is the reusable application package.
- `demo/tasks.py` is the task automation entrypoint.

## Domain Notes

- `notional` is the physical quantity.
- `volume` is the quote-value amount.
- Use `Decimal` for financial calculations.
- Trade-level realized variance and its endpoint metadata are retired; do not regenerate them or require them for candle collection, compaction, or cleanup.
- Do not sort or attempt to dedup timestamps, unless exchange APIs are known to return data out of order or with dups.

## Exchange Data Policy

- Trust exchange-reported market data. Preserve reported prices, quantities, funding rates, and timestamps using the venue's documented units and conventions.
- Do not reject, clamp, rewrite, or discard an observation merely because its values look implausible or contradictory. This includes inconsistent OHLC, zero or negative numeric values, and unusual timestamps. Additional data-quality filters require an explicit user request.
- Report a high below the low or an open or close outside that range to Sentry once per affected native candle fetch. Collection continues with the reported values even if the notification fails.
- Focus fixes and reviews on errors this project introduces: incorrect decoding or units, wrong market attribution, incomplete pagination, wrong fetch windows, incorrect aggregation, and loss or alteration of stored data.
- Validate the response structure and fields needed to interpret the requested data. An API error, undecodable response, or incomplete fetch must not become an empty successful result that authorizes deleting saved history.
- Validate derived data and reconstructed state against the authoritative venue inputs. Resampling, compaction, cleanup, and retries must preserve the observations and coverage they claim to replace.
- A synthetic implausible exchange value alone is not evidence of an implementation defect. Demonstrate what the implementation gets wrong when interpreting, transforming, or persisting the data; do not introduce speculative upstream-data policing as a fix.

## Symbol and Candle Configuration

- User-configured `Symbol` and `Candle` data settings are fixed after creation in the supported workflow. This includes symbol identity, `date_from`, storage modes and filters, and candle source, date bounds, window, threshold and adaptive parameters.
- In-place changes to those settings are outside the supported workflow unless the user explicitly requests support for them. Assess findings against this assumption; do not add configuration-refresh, migration or rebuild machinery solely to accommodate such changes, including collectors holding objects loaded before a configuration change.
- Operational controls such as `is_active`, exchange-discovered metadata, and collector-maintained state such as checkpoints are separate from these user-configured data settings.
- Historical backfills, retries and source corrections remain supported. Changing a command's requested dates is not a `Symbol` or `Candle` configuration change. Apply the trade-repair policy below when those writes affect existing candle history.

## Trade Repair and Candle Rebuilding

- Trade collection and candle generation are best effort. `TradeData.ok` records validation for diagnostics and trade retries; `ok=False` or `ok=None` must not by itself block initial candles, appends, adaptive warmups, or regeneration. Validation status alone must not raise a candle-task error or trigger backoff.
- Trade collection owns cache invalidation. Historical inserts and replacements affecting processed candle history roll back its cache to the preceding usable checkpoint and delete the dependent generated candles in the same transaction as the trade write. This includes missing partitions and repairs of `ok=None` or `ok=False` partitions. If no preceding checkpoint survives, keep the initial running state and original start for ordinary regeneration. Fixed-window corrections preserve later independent candles and checkpoints; threshold candles retain their sequential dependency.
- Commands and scheduled callbacks resume that remaining checkpoint through the ordinary aggregation path. Do not add a persistent rebuild field, a separate repair mode, validation gates, or a second calculation path. A later source correction performs the same invalidation again.
- The scheduled trade workflow automatically retries `ok=False` and `ok=None` partitions in the most recent hour, then fills gaps across the wider lookback. Keep the two-hour delay on trade compaction so it stays outside the automatic retry window.
- Manual historical trade retries are optional. When retrying compacted history, request the entire affected hour or day. The first write can replace the whole overlapping partition, so a narrow request or an interruption between writes can leave gaps. This is an accepted tradeoff for manual retries. Do not require `ok=True` on every source row for compaction or add partial file reconstruction to handle this case.
- Source repairs use the requested fetch range without automatically expanding it to compacted partition boundaries. Cache invalidation does not initiate additional historical API requests. Regeneration reads stored trades and may extend beyond an individual candle command's start.
- Adaptive candles retain their configured moving-average warmup and positive-threshold requirement. Correcting that warmup invalidates dependent output. `cache_reset` retains its existing calendar reset behavior: reaching a new year resets the running candle state, without replaying the previous year's candles. An adaptive threshold may use preceding-year trade summaries within its configured lookback.
- Adaptive checkpoints record the original requested history start in `history_from`. Backfill missing starts before upgrading. A skipped warmup can place the first checkpoint later than the original request.
- Keep trade writes and cache invalidation atomic. An actual trade-write failure restores the prior rows and caches. Explicit candle retries prepare their replacement before deleting saved output; ordinary generation checkpoints its progress. Use the caller's existing gap allowance throughout.
- Ordinary appends and content-preserving trade compaction reuse cached running totals. Do not add persistent partition fingerprints, duplicate source histories, or general historical replay to rediscover changes the trade writer can invalidate directly.
- Keep concise checks for concurrent source or candle writes. Compatibility is limited to actually deployed checkpoint formats and fields needed to resume; a bounded read to recover a missing calculation field is acceptable, a general legacy-history reconstruction framework is not.
- Repairs must use the supported trade collector/writer. Direct edits to database rows or stored files do not invalidate generated candles and require an explicit candle retry.

## Code Style

- Prefer "this project" in documentation and docstrings; reserve the package name for commands or identifiers that require it. Keep documentation self-contained without referring to downstream projects.
- Keep code concise and readable.
- Prefer minimal comments.
- Keep imports at the top of the file.
- Use distinct variable names; avoid shadowing.
- Avoid unnecessary intermediate variables unless they improve readability.
- Use short, clear abbreviations consistently, for example `df` for data frame and `cfg` for config.
- Avoid calling functions directly inside f-strings.
