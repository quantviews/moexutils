from datetime import datetime, timezone

import pytest

from deploy.topton import forward_shadow, reserve_shadow


@pytest.mark.parametrize('hour, minute, second, allowed', [
    (6, 59, 59, False), (7, 0, 0, True), (7, 5, 0, True), (7, 5, 1, False),
])
def test_forward_moscow_gate(hour, minute, second, allowed):
    assert forward_shadow.window(datetime(2026, 12, 28, hour, minute, second, tzinfo=timezone.utc)) is allowed


def test_reject_date_override(monkeypatch):
    monkeypatch.setattr('sys.argv', ['forward_shadow.py', '2026-12-24'])
    with pytest.raises(SystemExit, match='No date'):
        forward_shadow.main()


def test_approval_scope():
    item = dict(ticker='TEST', closing_date='2026-12-22', amount_rub='10')
    old = dict(accepted=[item])
    reserve_shadow.reviewed(old, [dict(item, status='new')])
    for changed in [[], [item, item], [dict(item, amount_rub='11')], [dict(item, ticker='OTHER')]]:
        with pytest.raises(ValueError):
            reserve_shadow.reviewed(old, changed)
