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
- Focus fixes and reviews on errors DQT introduces: incorrect decoding or units, wrong market attribution, incomplete pagination, wrong fetch windows, incorrect aggregation, and loss or alteration of stored data.
- Validate the response structure and fields needed to interpret the requested data. An API error, undecodable response, or incomplete fetch must not become an empty successful result that authorizes deleting saved history.
- Validate DQT-derived data and reconstructed state against the authoritative venue inputs. Resampling, compaction, cleanup, and retries must preserve the observations and coverage they claim to replace.
- A synthetic implausible exchange value alone is not evidence of a DQT defect. Demonstrate what DQT gets wrong when interpreting, transforming, or persisting the data; do not introduce speculative upstream-data policing as a fix.

## Code Style

- Keep code concise and readable.
- Prefer minimal comments.
- Keep imports at the top of the file.
- Use distinct variable names; avoid shadowing.
- Avoid unnecessary intermediate variables unless they improve readability.
- Use short, clear abbreviations consistently, for example `df` for data frame and `cfg` for config.
- Avoid calling functions directly inside f-strings.
