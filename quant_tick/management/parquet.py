"""Atomic Parquet exports for management commands."""

from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq


def write_parquet(output_path: str | Path, tables: Iterable[pa.Table]) -> int:
    """Stream batches and replace the destination only after a successful close.

    An empty export leaves the destination untouched and returns zero.
    """
    batches = (batch for batch in tables if batch.num_rows)
    table = next(batches, None)
    if table is None:
        return 0

    destination = Path(output_path)
    total_rows = 0
    with NamedTemporaryFile(
        dir=destination.parent, prefix=".dqt-", suffix=".tmp", delete_on_close=False
    ) as staged:
        with pq.ParquetWriter(staged, table.schema) as writer:
            while table is not None:
                writer.write_table(table)
                total_rows += table.num_rows
                table = next(batches, None)
        staged.close()
        Path(staged.name).replace(destination)
    return total_rows
