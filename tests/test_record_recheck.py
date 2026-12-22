import polars as pl
import pytest

from deploy.topton.record_recheck import merge_checks


def test_recheck_keeps_overnight_changes():
    report = pl.DataFrame({'check': ['stock_stale', 'perpetual_parameter_changed'], 'object': ['A', 'B']})
    assert merge_checks(report.head(1), report).equals(report)
    with pytest.raises(ValueError):
        merge_checks(report.head(0), report)
    with pytest.raises(ValueError):
        merge_checks(report, report)
