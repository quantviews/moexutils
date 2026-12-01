"""Portable, immutable equity research snapshots from one DuckLake version."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

SCHEMA_VERSION = 1
FILES = ("stocks", "indexes", "ruonia")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(frames: dict[str, pl.DataFrame]) -> dict:
    result = {}
    for name in FILES:
        frame = frames[name]
        keys = ["date"] if name == "ruonia" else ["date", "ticker"]
        required = {
            "stocks": ["adj_close", "close", "market_cap", "value_rub"],
            "indexes": ["close"], "ruonia": ["rate"],
        }[name]
        missing = set(keys + required) - set(frame.columns)
        if missing or frame.is_empty():
            raise ValueError(f"{name}: empty or missing columns {sorted(missing)}")
        if frame.select(keys).null_count().sum_horizontal().item():
            raise ValueError(f"{name}: null keys")
        if frame.select(keys).is_duplicated().any():
            raise ValueError(f"{name}: duplicate keys")
        result[name] = {
            "rows": frame.height, "first_date": str(frame["date"].min()),
            "last_date": str(frame["date"].max()),
            "nulls": {c: frame[c].null_count() for c in required},
        }
        if "ticker" in keys:
            result[name]["tickers"] = frame["ticker"].n_unique()
    if not {"MCFTR", "IMOEX"}.issubset(set(frames["indexes"]["ticker"])):
        raise ValueError("MCFTR and IMOEX are required; no silent benchmark fallback")
    return result


def write_snapshot(frames: dict[str, pl.DataFrame], destination: Path, *, source: dict) -> Path:
    """Publish only after validating all tables. Existing snapshots are immutable."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    coverage = audit(frames)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=destination.parent))
    try:
        for name, frame in frames.items():
            if name in FILES:
                keys = ["date"] if name == "ruonia" else ["ticker", "date"]
                frame.sort(keys).write_parquet(stage / f"{name}.parquet", compression="zstd")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": source, "coverage": coverage,
            "files": {f"{n}.parquet": sha256(stage / f"{n}.parquet") for n in FILES},
            "limitations": [
                "Working stock universe, not the full exchange universe",
                "Restated adjusted prices and share counts; not historical knowledge vintages",
                "Book-to-market and observed historical bid/ask are unavailable",
            ],
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.rename(stage, destination)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return destination


def read_snapshot(path: Path) -> tuple[dict[str, pl.DataFrame], dict]:
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported equity snapshot schema")
    for name in FILES:
        file = f"{name}.parquet"
        if manifest["files"].get(file) != sha256(path / file):
            raise ValueError(f"Snapshot checksum mismatch: {file}")
    frames = {name: pl.read_parquet(path / f"{name}.parquet") for name in FILES}
    audit(frames)
    return frames, manifest


def export_snapshot(destination: Path, *, as_of: int | None = None) -> Path:
    from . import lake

    snapshot = int(lake.snapshots()["snapshot_id"].max()) if as_of is None else int(as_of)
    # Read the already materialized adjusted table: no current filesystem registries
    # are applied to a historical snapshot.
    frames = {
        "stocks": lake.query(f"SELECT date,ticker,close,adj_close,market_cap,value_rub "
                             f"FROM {lake.ref('stocks_adjusted', snapshot)} ORDER BY ticker,date"),
        "indexes": lake.query(f"SELECT date,ticker,close FROM {lake.ref('indexes', snapshot)} "
                              "WHERE ticker IN ('MCFTR','IMOEX') ORDER BY ticker,date"),
        "ruonia": lake.query(f"SELECT date,rate,published FROM {lake.ref('ruonia', snapshot)} ORDER BY date"),
    }
    return write_snapshot(frames, destination, source={"provider": "moexutils/DuckLake", "snapshot_id": snapshot})
