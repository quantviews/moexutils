import json
from datetime import datetime

import pytest

from moexutils import nas_health as h


@pytest.fixture
def receipt(tmp_path):
    p = tmp_path / 'latest.json'
    p.write_text(json.dumps(dict(verified_at='2026-12-13T14:26:42+03:00',
                                 run_id='2026-12-12T00:30:02', files=12, version=36163,
                                 snapshot='a'*64, stage='private-path')))
    return p


def check(path, stamp='2026-12-13 15:00', **kw):
    task = dict(name=h.TASK, state='Ready', last_result=0, last_attempt='2026-12-13T14:20:00+03:00')
    task.update(kw)
    record = dict(details={}, state='ok', quality=dict(status='observed', findings=[]), schedules=[])
    h.attach(record, path, [task], datetime.fromisoformat(stamp).replace(tzinfo=h.MSK))
    assert 'private-path' not in str(record)
    assert 'a'*64 not in str(record)
    return record


def test_after_weekend_and_grace(receipt):
    for date in ['2026-12-13 15:00','2026-12-14 08:00','2026-12-15 04:09']:
        assert check(receipt, date)['details']['nas_backup']['status'] == 'verified'
    r = check(receipt, '2026-12-15 04:10')
    assert r['state'] == 'degraded'
    assert r['quality']['findings'] == ['nas_backup_overdue']


@pytest.mark.parametrize('status,params', [
    ('disabled', dict(state='Disabled')),
    ('running', dict(state='Running')),
    ('stuck', dict(state='Running', last_attempt='2026-12-13T08:20:00+03:00')),
    ('failed', dict(last_result=1, last_attempt='2026-12-13T14:50:00+03:00')),
    ('verified', dict(last_result=1)),
])
def test_task_status(receipt, status, params):
    r = check(receipt, **params)
    assert r['details']['nas_backup']['status'] == status
    assert '36163' in r['details']['review_notes'][0]


def test_unavailable_or_bad_receipt(receipt):
    assert check(receipt, '2026-12-12 08:00')['quality']['findings'] == ['nas_backup_invalid']
    receipt.write_text('{}')
    assert check(receipt)['state'] == 'degraded'
    assert check(receipt.parent/'missing')['quality']['findings'] == ['nas_backup_missing']
    assert h.observe(receipt, [], datetime.now(h.MSK))['status'] == 'unknown'
