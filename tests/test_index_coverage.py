from datetime import date

import polars as pl
import pytest

from moexutils import index_coverage as coverage


def test_partial_date_is_not_complete(monkeypatch):
    day = date(2026, 12, 28)
    keys = pl.DataFrame({"BOARDID": ["A", "B"], "SECID": ["x", "x"], "date": [day, day]})
    monkeypatch.setattr(coverage.iss, "history_day", lambda *_: keys)
    monkeypatch.setattr(coverage.lake, "query", lambda *_: keys.head(1))
    monkeypatch.setattr(coverage.lake, "write", lambda *_: pytest.fail("audit wrote to lake"))
    with pytest.raises(ValueError, match="coverage differs"):
        coverage.check_recent()
    assert coverage.audit_day(day, None)["missing"] == {"B": 1}
    monkeypatch.setattr(coverage.lake, "query", lambda *_: keys)
    assert not coverage.audit_day(day, None)["missing"]
    monkeypatch.setattr(coverage.iss, "history_day", lambda *_: pl.concat([keys, keys]))
    with pytest.raises(ValueError, match="Duplicate"):
        coverage.audit_day(day, None)
