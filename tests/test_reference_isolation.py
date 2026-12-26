from datetime import date
from unittest.mock import Mock

import polars as pl
import pytest

from moexutils import refdata, refdata_pages
from deploy.topton.session_shadow import reference_notice


def test_restricted_shadow_retries_same_loader_and_recovers(monkeypatch):
    load = Mock(side_effect=[refdata_pages.AccessRestricted(), 42])
    monkeypatch.setattr(refdata, "update_refdata", load)
    monkeypatch.setattr(refdata, "_processed_until", lambda: date(2026, 12, 22))
    assert not refdata.market_update(shadow=True)
    assert refdata.market_update(shadow=True)
    assert load.call_count == 2


@pytest.mark.parametrize("shadow,baseline,error", [
    (False, True, refdata_pages.AccessRestricted),
    (True, False, refdata_pages.AccessRestricted),
    (True, True, refdata_pages.InvalidResponse),
    (True, True, ValueError),
    (True, True, OSError),
])
def test_fail_closed(monkeypatch, shadow, baseline, error):
    monkeypatch.setattr(refdata, "update_refdata", Mock(side_effect=error()))
    monkeypatch.setattr(refdata, "_processed_until", lambda: date(2026, 12, 22) if baseline else None)
    with pytest.raises(error):
        refdata.market_update(shadow=shadow)


def test_cutoff_checked_at_requested_version(monkeypatch):
    query = Mock(return_value=pl.DataFrame({"date": [date(2026, 12, 18)]}))
    monkeypatch.setattr(refdata.lake, "query", query)
    refdata.require_coverage("2026-12-20", 123)
    assert "123" in query.call_args.args[0]
    with pytest.raises(ValueError, match="unavailable"):
        refdata.refdata_at("2026-12-21", as_of=123)
    assert query.call_count == 2


def test_shadow_discloses_blocked_calculations():
    marker = refdata.restrictions(date(2026, 12, 22), "2026-12-24")
    for name in ("moexutils", "moex-data", "moex-analytics", "vectorbt"):
        row = dict(name=name, details={}, errors=[], state="ok")
        reference_notice(row, marker)
        if name == "vectorbt":
            assert row["state"] == "ok"
        else:
            assert row["state"] == "degraded"
            assert row["details"]["reference_data"]["through"] == "2026-12-22"
            assert "bond_size_refresh" in row["details"]["reference_data"]["blocked"]
    with pytest.raises(ValueError):
        refdata.restrictions(date(2026, 12, 24), "2026-12-24")
