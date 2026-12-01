from datetime import date

import polars as pl
import pytest

from moexutils.equity_snapshot import audit, read_snapshot, write_snapshot


def sample():
    return {
        "stocks": pl.DataFrame({"date": [date(2024, 1, 1)], "ticker": ["SBER"],
            "close": [100.], "adj_close": [100.], "market_cap": [1000.], "value_rub": [10.]}),
        "indexes": pl.DataFrame({"date": [date(2024, 1, 1)] * 2,
            "ticker": ["MCFTR", "IMOEX"], "close": [100., 100.]}),
        "ruonia": pl.DataFrame({"date": [date(2024, 1, 1)], "rate": [10.]}),
    }


def test_immutable_roundtrip_and_corruption(tmp_path):
    path = tmp_path / "snapshot"
    write_snapshot(sample(), path, source={"snapshot_id": 1})
    assert read_snapshot(path)[1]["source"]["snapshot_id"] == 1
    with pytest.raises(FileExistsError):
        write_snapshot(sample(), path, source={})
    with (path / "stocks.parquet").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        read_snapshot(path)


def test_duplicate_keys_rejected():
    frames = sample()
    frames["stocks"] = pl.concat([frames["stocks"]] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        audit(frames)
