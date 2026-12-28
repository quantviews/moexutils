from datetime import date, datetime
import hashlib
import json

import pytest

from deploy.topton import market_events as ev


def test_calendar_gate(tmp_path):
    day, prior = date(2026, 12, 22), date(2026, 12, 21)
    args = (day, str(prior), [prior, day], tmp_path, lambda _: [prior, day])
    assert not ev.closed(*args)
    (tmp_path/'status.json').write_text(json.dumps(dict(session_date=str(day), published_ready=True)))
    (tmp_path/'calendar.parquet').write_bytes(b'dates')
    (tmp_path/'pointer.json').write_text(json.dumps(dict(
        session_date=str(day), calendar_complete_through=str(day),
        calendar={'sha256': hashlib.sha256(b'dates').hexdigest()})))
    assert ev.closed(*args)
    with pytest.raises(ValueError):
        ev.closed(*args[:-1], lambda _: [prior])
    (tmp_path/'calendar.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError):
        ev.closed(*args)
    assert ev.closed(date(2026,12,26), '2026-12-25', [date(2026,12,25)], tmp_path, None)
    with pytest.raises(ValueError):
        ev.closed(date(2026,12,26), '2026-12-24', [date(2026,12,25)], tmp_path, None)


def test_one_key_per_verified_edition(monkeypatch):
    calls = []
    def api(path, body=None):
        if body is None:
            return dict(id='deployment', path=str(ev.HERE), entrypoint='event_flow.py:cycle',
                        work_pool_name='moex-topton', paused=False, schedules=[])
        calls.append(body['idempotency_key'])
        return dict(id='run', deployment_id='deployment', parameters=body['parameters'], state_type='SCHEDULED')
    monkeypatch.setattr(ev,'api',api)
    p = dict(period='2026-12-21', session='2026-12-22', version=9, fingerprint='a'*64)
    ev.submit(p)
    ev.submit(dict(reversed(list(p.items()))))
    ev.submit(dict(p, version=10))
    assert calls[0] == calls[1] != calls[2]


def test_wait_for_fresh_input(tmp_path, monkeypatch):
    monkeypatch.setattr(ev.dag,'OPS',tmp_path)
    now = datetime.fromisoformat('2026-12-22T09:30:00+03:00')
    for day in ('21', '22'):
        (tmp_path/'refresh.json').write_text(json.dumps(
            dict(verified_at='2026-12-'+day+'T04:30:00+03:00')))
        if day=='22':
            (tmp_path/'refresh.pending').touch()
        assert ev.edition(now, None, None) is None
