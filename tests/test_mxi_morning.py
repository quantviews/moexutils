from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest

from deploy.topton import mxi_morning as run


def test_independent_rfud_confirmation_and_cache(tmp_path, monkeypatch):
    day = date(2026, 12, 14)
    payload = {'history.cursor': dict(columns=['INDEX', 'TOTAL', 'PAGESIZE'], data=[[0, 1000, 100]]),
               'history': dict(columns=['TRADEDATE', 'BOARDID', 'SECID'], data=[[str(day), 'RFUD', 'A']]*100)}
    assert run.evidence(payload, day)
    with pytest.raises(ValueError):
        run.evidence(payload, date(2026, 12, 13))
    payload['history']['data'] = []
    with pytest.raises(ValueError):
        run.evidence(payload, day)
    payload['history.cursor']['data'][0][1] = 0

    class Response:
        def json(self):
            return payload

    def get(url, params, folder):
        run.m.save(folder/'request.json', dict(url=url, params=params))
        run.m.save(folder/'response.bin', payload)
        run.m.save(folder/'http.json', dict(status=200, response_sha256=run.m.sha(folder/'response.bin')))
        return Response(), None

    monkeypatch.setattr(run.x, 'get', get)
    proof = run.rfud(tmp_path, day, False)
    monkeypatch.setattr(run.x, 'get', lambda *_: pytest.fail('Duplicate HTTP request'))
    assert run.rfud(tmp_path, day, False) == proof
    with pytest.raises(ValueError):
        run.rfud(tmp_path, day, True)
    (tmp_path/str(day)/'response.bin').write_bytes(b'changed')
    with pytest.raises(ValueError):
        run.rfud(tmp_path, day, False)


@pytest.mark.parametrize('bad', ['none', 'missing', 'changed', 'late', 'weekend'])
def test_native_morning(tmp_path, monkeypatch, bad):
    day = date(2026, 12, 19 if bad == 'weekend' else 15)
    dates = run.x.calendar(day)
    now = datetime(day.year, day.month, day.day, 9, 0, 5, tzinfo=run.m.MSK)
    monkeypatch.setattr(run.m, 'now', lambda: now)
    calls = []

    def positions(folder, day):
        calls.append('positions')
        rows = [dict(date=d, asset='MXI', is_fiz=g, open_position_long=5, open_position_short=4)
                for d in dates[:-1] for g in (0, 1)]
        if bad == 'missing':
            rows.pop()
        pl.from_dicts(rows).write_parquet(folder/'positions.parquet')
        return dict(observed_at=now.isoformat())

    def board(*args):
        nonlocal now
        calls.append('board')
        if bad == 'late':
            now = now.replace(hour=10)

        class Response:
            def json(self):
                return {}
        return Response(), now

    monkeypatch.setattr(run.x, 'positions', positions)
    monkeypatch.setattr(run.x, 'get', board)
    monkeypatch.setattr(run.m, 'market_evidence', lambda *_: [dict(secid='synthetic')])
    monkeypatch.setattr(run, 'checked_calendar', lambda *_: (dates, 123))
    root = tmp_path/'reports/mxi-forward-input'
    latest = root/'latest.json'
    if bad == 'missing':
        with pytest.raises(ValueError, match='Incomplete'):
            run.tick(tmp_path)
        assert not latest.exists()
        return
    run.tick(tmp_path)
    run.tick(tmp_path)
    if bad == 'weekend':
        assert not calls and not latest.exists()
        return
    now = now.replace(minute=30)
    if bad == 'changed':
        source = next(tmp_path.rglob('positions.parquet'))
        source.write_bytes(source.read_bytes()+b'changed')
    if bad in ('changed', 'late'):
        with pytest.raises((ValueError, pl.exceptions.PolarsError)):
            run.tick(tmp_path)
        assert not latest.exists() and not run.m.load(root/'status.json')['published_ready']
        return
    run.tick(tmp_path)
    run.tick(tmp_path)
    now = now.replace(minute=40)
    run.tick(tmp_path)
    proof = root/'verified'/f'{day}.json'
    assert run.m.load(proof)['pointer_sha256'] == run.m.sha(latest)
    run.tick(tmp_path)
    assert calls == ['positions', 'board']
    path = Path(run.m.load(latest)['calendar']['path'])
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact'):
        run.tick(tmp_path)
    now = now.replace(hour=10)
    run.tick(tmp_path)
    assert calls == ['positions', 'board']
