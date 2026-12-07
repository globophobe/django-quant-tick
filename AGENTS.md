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
- Do not sort or attempt to dedup timestamps, unless exchange APIs are known to return data out of order or with dups.

## Exchange Data Policy

- Trust exchange-reported market data. Preserve reported prices, quantities, funding rates, and timestamps using the venue's documented units and conventions.
- Do not reject, clamp, rewrite, or discard an observation merely because its values look implausible or contradictory. This includes inconsistent OHLC, zero or negative numeric values, and unusual timestamps. Additional data-quality filters require an explicit user request.
- Focus fixes and reviews on errors this project introduces: incorrect decoding or units, wrong market attribution, incomplete pagination, wrong fetch windows, incorrect aggregation, and loss or alteration of stored data.
- Validate the response structure and fields needed to interpret the requested data. An API error, undecodable response, or incomplete fetch must not become an empty successful result that authorizes deleting saved history.
- Validate derived data and reconstructed state against the authoritative venue inputs. Resampling, compaction, cleanup, and retries must preserve the observations and coverage they claim to replace.
- A synthetic implausible exchange value alone is not evidence of an implementation defect. Demonstrate what the implementation gets wrong when interpreting, transforming, or persisting the data; do not introduce speculative upstream-data policing as a fix.

## Symbol and Candle Configuration

- User-configured `Symbol` and `Candle` data settings are fixed after creation in the supported workflow. This includes symbol identity, `date_from`, storage modes and filters, and candle source, date bounds, window, threshold and adaptive parameters.
- In-place changes to those settings are outside the supported workflow unless the user explicitly requests support for them. Assess findings against this assumption; do not add configuration-refresh, migration or rebuild machinery solely to accommodate such changes, including collectors holding objects loaded before a configuration change.
- Operational controls such as `is_active`, exchange-discovered metadata, and collector-maintained state such as checkpoints and rebuild requests are separate from these user-configured data settings.
- Historical backfills, retries and source corrections remain supported. Changing a command's requested dates is not a `Symbol` or `Candle` configuration change. Apply the trade-repair policy below when those writes affect existing candle history.

## Trade Repair and Candle Rebuilding

- Trade collection and candle generation are best effort. `TradeData.ok` records validation for diagnostics and trade retries; `ok=False` or `ok=None` must not by itself block initial candles, appends, adaptive warmups, or pending rebuilds.
- Repairs use the same available-data policy as ordinary generation, including the existing callback gap allowance. A successful rebuild may use incomplete or unverified trades and clear its request; a later trade correction must request another rebuild. Validation status alone must not raise a candle-task error or trigger backoff.
- Preserve atomic replacement on actual failures such as unreadable input, an interrupted write, or a gap beyond the caller's supported allowance. Validation mismatches alone are not such failures. Adaptive candles still require enough warmup history and a positive calculated threshold; a nonpositive threshold emits no candles and retains a checkpoint for later corrections.
- Trade collection owns invalidation. Historical inserts and replacements affecting processed candle history must record the earliest pending rebuild in the same transaction as the trade write. This includes filling missing partitions and repairing `ok=None` or `ok=False` partitions. All supported trade writers must use this handoff.
- Commands and scheduled callbacks consume the same persisted rebuild request. Rebuild the affected history before clearing it; preserve existing candles, checkpoints, and the request until replacement commits. Do not infer the need to rebuild from whether an old failed row still exists.
- A repair may extend beyond an individual command's dates. Producing additional correct candles during that repair is not itself a defect and does not require new command-range restrictions.
- Ordinary appends and content-preserving trade compaction reuse cached running totals. Do not add persistent partition fingerprints, duplicate source histories, or general historical replay to rediscover changes that the trade writer can record directly.
- Keep atomic replacement and concise checks for concurrent source or candle writes. Fix the trade-write-to-rebuild connection instead of adding fallback branches and repeated file reads to normal candle resume.
- Keep compatibility limited to actually deployed checkpoint formats and the fields needed to resume. A bounded read to recover a missing calculation field is acceptable; a general legacy-history reconstruction framework is not. Do not add compatibility healing for never-deployed intermediate states.
- Repairs must use the supported trade collector/writer. Direct edits to database rows or stored files do not automatically notify candle rebuilding and require an explicit candle rebuild.

## Code Style

- Prefer "this project" in documentation and docstrings; reserve the package name for commands or identifiers that require it. Keep documentation self-contained without referring to downstream projects.
- Keep code concise and readable.
- Prefer minimal comments.
- Keep imports at the top of the file.
- Use distinct variable names; avoid shadowing.
- Avoid unnecessary intermediate variables unless they improve readability.
- Use short, clear abbreviations consistently, for example `df` for data frame and `cfg` for config.
- Avoid calling functions directly inside f-strings.
