# Equity research snapshots

`moexutils.equity_snapshot.export_snapshot(path, as_of=None)` exports stocks,
MCFTR/IMOEX and RUONIA from a single DuckLake snapshot. `as_of` is an integer
snapshot ID; omitted means the latest ID pinned before any table read.
It reads materialized `stocks_adjusted`, without applying current CSV registries.

The destination must not exist. Tables are validated, written to a staging
directory, checksummed and atomically renamed. `read_snapshot` verifies checksums
and schema before use. `manifest.json` records snapshot ID and coverage per table.
Snapshots are portable Parquet files; the consumer does not need PostgreSQL.

The universe is the working stock set, not all MOEX securities. Adjusted prices
and capitalization may have been restated. There is no point-in-time fundamentals
or historical bid/ask guarantee. Published rate dates are retained for audit.
Keep snapshots outside Git; their retention is independent of DuckLake's 30 days.

Tests: `python -m pytest tests/test_equity_snapshot.py`.
