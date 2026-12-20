from datetime import datetime, timedelta

import pytest

from moexutils import financial_watch as watch

NOW = datetime(2026, 12, 12, 20, tzinfo=watch.MSK)
LOG = """===== start 12.12.2026  0:30:01,05
===== exit 0 12.12.2026  0:47:46,13
"""


def test_due_slot_grace_and_weekend():
    assert not watch.writer(LOG, NOW)
    assert not watch.writer(LOG, NOW.replace(day=15, hour=1, minute=4))
    assert 'nightly' in watch.writer(LOG, NOW.replace(day=15, hour=1, minute=5))
    assert 'nightly' in watch.writer(LOG.replace('exit 0', 'exit 1'), NOW)
    assert 'nightly' in watch.writer(LOG.split('===== exit')[0], NOW)


def test_quality_and_age():
    qc = dict(status='issues', findings=[dict(check='stock_trading_restricted')], checked_at=NOW.isoformat())
    rows = [dict(table=t, status='observed', last='2026-12-11') for t in ('stocks_adjusted', 'indexes', 'bonds', 'futures')]
    record = dict(details=dict(lake=dict(latest_quality=qc, datasets=rows)))
    assert not watch.freshness(NOW, record, NOW)
    assert not watch.freshness(NOW, record, NOW + timedelta(minutes=91))
    assert not watch.freshness(NOW, record, NOW + timedelta(hours=6))
    assert 'delivery' in watch.freshness(NOW, record, NOW + timedelta(hours=6, seconds=1))
    qc['findings'].append(dict(check='bonds_stale'))
    assert list(watch.freshness(NOW, record, NOW)) == ['data:bonds_stale']


def test_send_only_new_and_retry_unconfirmed(tmp_path):
    path = tmp_path/'status.json'
    sent = []

    def send(text):
        sent.append(text)
        return True

    for problems in ({}, {'a': 'A'}, {'a': 'A'}, {'a': 'A', 'b': 'B'}, {}):
        watch.notify(path, problems, NOW, send)
    with pytest.raises(RuntimeError):
        watch.notify(path, {'a': 'A'}, NOW, lambda _: False)
    watch.notify(path, {'a': 'A'}, NOW, send)
    assert sent == ['MOEX · A', 'MOEX · B', 'MOEX · A']
