from datetime import date
import hashlib
import json

import polars as pl
import pytest

from deploy.topton import accept_shadow, direct_shadow, private_cycle, private_inputs, session_shadow


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding='utf8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_collect_excludes_unneeded_config(tmp_path):
    save(tmp_path/'workspace-config.json', {'telegram': {'aliases': {}, 'token': 'not-for-export'}})
    save(tmp_path/'workspace/workspace.json', dict(id='test', market={'snapshot_id': 1}))
    save(tmp_path/'workspace/refresh-status.json', dict(state='complete', completed_at='2026-12-10'))
    save(tmp_path/'research/telegram.json', dict(posts=['test'], checked_at='2026-12-10'))
    save(tmp_path/'registry/control-center.json', dict(publications=['test']))
    assert b'not-for-export' not in b''.join(private_inputs.collect(tmp_path, tmp_path))
    save(tmp_path/'workspace/refresh-status.json', dict(state='failed'))
    with pytest.raises(ValueError, match='Incomplete'):
        private_inputs.collect(tmp_path, tmp_path)
    save(tmp_path/'workspace-config.json', {'telegram': {'archive': '../telegram.json'}})
    with pytest.raises((ValueError, FileNotFoundError)):
        private_inputs.collect(tmp_path, tmp_path)


@pytest.mark.parametrize('fault', ['ok', 'late', 'duplicate', 'missing', 'changed'])
def test_recorded_session(tmp_path, fault):
    day = date(2026, 12, 10)
    path = tmp_path/'observations/mxi-20261024/deliveries'/str(day)
    path.mkdir(parents=True)
    journal = tmp_path/'journal'
    available = '2026-12-10T09:30:00+03:00'
    meta = dict(session_date=str(day), available_at=available, calendar_complete_through=str(day))
    save(path/'status.json', dict(session_date=str(day), published_ready=True))
    groups = [0] if fault == 'missing' else [0, 1]
    for name, frame in {
        'calendar': pl.DataFrame({'date': [day]}),
        'tradable': pl.DataFrame({'date': [day], 'tradable': [True]}),
        'positions': pl.DataFrame({'date': [date(2026, 12, 9)]*len(groups),
                                  'asset': ['MXI']*len(groups), 'is_fiz': groups})
    }.items():
        target = path/(name+'.parquet')
        frame.write_parquet(target)
        meta[name] = dict(sha256=session_shadow.sha(target), available_at=available)
    if fault == 'late':
        meta['positions']['available_at'] = '2026-12-10T10:01:00+03:00'
    pointer = save(path/'pointer.json', meta)
    decision = journal/'decisions'/f'{day}.json'
    digest = save(decision, dict(orders_sent=False, session_date=str(day), input_pointer_sha256=pointer,
                                 input_metadata=meta, source_files=meta, cutoff='2026-12-10T10:00:00+03:00',
                                 recorded_at='2026-12-10T07:00:04+00:00'))
    event = dict(status='signal_recorded', decision_sha256=digest, decision=decision.name, orders_sent=False)
    save(journal/'events/one.json', event)
    if fault == 'duplicate':
        save(journal/'events/two.json', event)
    if fault == 'changed':
        (path/'calendar.parquet').write_bytes(b'changed')
    if fault == 'ok':
        assert session_shadow.decision_at(tmp_path, journal, day)['rows'] == 2
    else:
        with pytest.raises(ValueError):
            session_shadow.decision_at(tmp_path, journal, day)


def test_refuse_nonshadow_and_corrupt_feeds():
    doc = dict(records=[dict(project_id=i, details={}) for i in range(6)],
               audience='owner', source_id='financial_analytics', generated_at='2026-12-13')
    raw = json.dumps(doc).encode()
    digest = hashlib.sha256(raw).hexdigest()
    pointer = dict(doc, sha256=digest, result_ref=f'result-{digest}.json')
    with pytest.raises(ValueError, match='shadow'):
        accept_shadow.verify(pointer, raw)
    with pytest.raises(ValueError, match='Unexpected'):
        accept_shadow.verify(pointer, raw+b' ')


def test_private_monotonic(tmp_path):
    old, candidate = tmp_path/'old', tmp_path/'candidate'
    for name in (old, candidate):
        save(name/private_inputs.FILES[2], dict(completed_at='2026-12-10T18:00:00+03:00'))
        save(name/private_inputs.FILES[3], dict(checked_at='2026-12-10T22:00:00+03:00'))
    private_cycle.monotonic(old, candidate)
    save(candidate/private_inputs.FILES[3], dict(checked_at='2026-12-09T22:00:00+03:00'))
    with pytest.raises(ValueError, match='Older'):
        private_cycle.monotonic(old, candidate)


def test_wrong_shadow_receipt(monkeypatch):
    monkeypatch.setattr(direct_shadow, 'verify', lambda p, b: (p, 'a', dict(snapshot=1)))
    payload = b'["2026-12-10","one"]\n["2026-12-11","two"]'
    rows = [dict(session=day, sha256='a', snapshot=1, projects=6, shadow_only=True)
            for day in ['2026-12-10', '2026-12-11']]
    assert direct_shadow.receipts(payload, '\n'.join(map(json.dumps, rows))) == rows
    rows[1]['sha256'] = 'b'
    with pytest.raises(ValueError, match='Unmatched'):
        direct_shadow.receipts(payload, '\n'.join(map(json.dumps, rows)))
