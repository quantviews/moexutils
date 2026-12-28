"""Synthetic only. No shell, network, scheduler, broker or live lake."""
from datetime import datetime, timedelta
import json
import sys
from types import SimpleNamespace

import pytest

from deploy.topton import bond_recovery as br, direct_shadow as direct, market_events
from deploy.topton import receipt_recovery as rr
from test_shadow_time import EARLY, NOW, sample


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding='utf8')
    return path


def tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def case(tmp_path, monkeypatch):
    base, ops = tmp_path/'transition', tmp_path/'ops'
    day = '2026-03-05'
    other = tmp_path/'receiver'
    monkeypatch.setattr(direct, 'BASE', base)
    monkeypatch.setattr(br, 'OPS', ops)
    monkeypatch.setattr(market_events.dag, 'OPS', ops)
    monkeypatch.setattr(direct, 'native_period', lambda *args: datetime.fromisoformat('2026-03-04').date())
    monkeypatch.setattr(direct, 'direct', lambda *a: pytest.fail('must not send'))
    monkeypatch.setattr(direct, 'inputs', lambda: pytest.fail('must not substitute current session'))
    monkeypatch.setattr(br, 'call', lambda *a, **k: pytest.fail('must not update or back up'))
    monkeypatch.setattr(rr, 'now', lambda: datetime.fromisoformat('2026-03-06T00:01:00+03:00'))
    ops.mkdir()
    base.mkdir()
    for path in (base/'direct.lock', ops/'backup.lock', ops/'reconciliation.lock',
                 ops/'enable-bond-recovery'):
        path.touch()
    doc, rows = sample()
    backup = dict(version=7, fingerprint='a'*64, verified_at=EARLY)
    for name in ('moexutils', 'moex-data'):
        rows[name]['details']['shadow_backup'] = backup
        rows[name]['details']['lake']['latest_quality']['status'] = 'issues'
    for row in rows.values():
        row['state'] = 'degraded'
    write(ops/'published.json', dict(backup, prepared_at=EARLY, snapshot='b'*64))
    write(ops/'refresh.json', dict(snapshot=7, verified_at=EARLY, fingerprint='a'*64, status='issues',
                                   periods=dict.fromkeys(br.TABLES, '2026-03-04')))
    mxi = rows['futures-analytics']['details']['archived_session_audit'].copy()
    arrived = mxi.pop('received_at')
    monkeypatch.setattr(rr.mxi_landing, 'accepted', lambda *a: dict(audit=mxi, received_at=arrived))
    private = tmp_path/'private'
    files = rr.session_shadow.FILES
    write(private/files[1], dict(as_of_max=EARLY))
    write(private/files[2], dict(completed_at=EARLY))
    write(private/files[3], dict(checked_at=EARLY))
    rows['research-program-2027']['input_version'] = rr.sha(write(private/files[4], []).read_bytes())
    monkeypatch.setattr(direct, 'folder', lambda version: private if version == 'c'*64 else pytest.fail())
    meta = dict(snapshot=7, backup='b'*64, version='c'*64, decision_day=mxi['session'], sessions=[day])
    for n, folder in enumerate(['sessions-previous', 'sessions-abcdefgh']):
        doc['edition'] = n
        raw = json.dumps(doc).encode()
        digest = rr.sha(raw)
        pointer = dict(source_id=doc['source_id'], audience='owner', generated_at=NOW, sha256=digest,
                       result_ref=f'result-{digest}.json')
        source = base/folder/day
        dest = other/day/digest
        for path in (source, dest/'feeds/financial-analytics'):
            write(path/'latest.json', pointer)
            (path/pointer['result_ref']).write_bytes(raw)
        state = dict(state='connected', rows=[dict(id=i, version=digest) for i in range(6)])
        write(dest/'state/snapshot.json', dict(sources=dict(financial_analytics=state)))
        receipt = dict(session=day, snapshot=7, sha256=digest, projects=6, shadow_only=True,
                       received_at=NOW if not n else '2026-03-05T07:11:00.005Z')
        proof = write(dest/'receipt.json', receipt)
        job = dict(folder=folder, inputs=meta)
        if not n:
            old = dict(job, receipts=[receipt], delivered_at=NOW)
            write(base/'delivered-shadow.json', old)
        else:
            pending = write(base/'pending-shadow.json', job)
    return SimpleNamespace(**locals())


def test_dry_run_and_replay(case):
    c = case
    before = tree(c.tmp_path)
    result = rr.finish(c.base, c.other)
    assert result['status'] == 'would_finalize' and tree(c.tmp_path) == before
    token = result['token']
    completed = rr.finish(c.base, c.other, token)
    assert completed['status'] == 'completed' and not completed['readiness_event']
    assert direct.read(c.source.parent/'acceptance.json')['previous'] == c.old
    assert direct.read(c.source.parent/'completed-pending.json') == c.job
    assert direct.read(c.base/'delivered-shadow.json')['receipts'] == [c.receipt]
    after = tree(c.tmp_path)
    assert rr.finish(c.base, c.other, token) == completed and after == tree(c.tmp_path)
    assert direct.read(c.ops/'published.json')['version'] == 7


@pytest.mark.parametrize('bad', ['other', 'missing', 'future', 'shadow', 'pointer', 'body', 'source',
                                 'snapshot', 'session', 'projects', 'time', 'receiver', 'period'])
def test_stop_before_writes(case, bad):
    c = case
    token = rr.finish(c.base, c.other)['token']
    if bad == 'missing':
        c.proof.rename(c.dest/'saved')
    elif bad == 'other':
        write(c.proof, c.old['receipts'][0])
    elif bad == 'pointer':
        write(c.source/'latest.json', dict(c.pointer, extra=True))
    elif bad == 'body':
        (c.source/c.pointer['result_ref']).write_bytes(b'changed')
    elif bad == 'receiver':
        c.state['rows'][1]['id'] = 0
        write(c.dest/'state/snapshot.json', dict(sources=dict(financial_analytics=c.state)))
    elif bad == 'source':
        write(c.pending, dict(c.job, inputs=dict(c.meta, decision_day='2026-03-01')))
    elif bad == 'period':
        write(c.ops/'published.json', dict(direct.read(c.ops/'published.json'), snapshot='d'*64))
    else:
        changes = dict(future=dict(received_at='2026-03-06T03:00:00Z'), shadow=dict(shadow_only=False),
                       snapshot=dict(snapshot=8), session=dict(session='2026-03-06'), projects=dict(projects=5),
                       time=dict(received_at=EARLY))
        write(c.proof, dict(c.receipt, **changes[bad]))
    before = tree(c.tmp_path)
    with pytest.raises((ValueError, FileNotFoundError)):
        rr.finish(c.base, c.other, token)
    with pytest.raises(ValueError, match='unconfirmed'):
        br.cycle()
    assert tree(c.tmp_path) == before


def test_changed_valid_receipt_requires_new_plan(case):
    c = case
    token = rr.finish(c.base, c.other)['token']
    write(c.proof, dict(c.receipt, received_at='2026-03-05T07:11:01Z'))
    with pytest.raises(ValueError, match='dry-run'):
        rr.finish(c.base, c.other, token)
    assert c.pending.exists() and not (c.source.parent/'acceptance.json').exists()


@pytest.mark.parametrize('stop', ['plan', 'audit', 'accept'])
def test_restart_after_durable_step(case, monkeypatch, stop):
    c = case
    store = rr.store
    token = rr.finish(c.base, c.other)['token']

    def interrupted(path, obj, **kwargs):
        store(path, obj, **kwargs)
        if path.name == dict(plan='acceptance.json', audit=c.digest+'.json', accept='delivered-shadow.json')[stop]:
            raise InterruptedError

    monkeypatch.setattr(rr, 'store', interrupted)
    with pytest.raises(InterruptedError):
        rr.finish(c.base, c.other, token)
    assert c.pending.exists()
    monkeypatch.setattr(rr, 'store', store)
    assert rr.finish(c.base, c.other, token)['status'] == 'completed'
    assert len(list((c.base/'delivery-audits').glob('*/*.json'))) == 1


@pytest.mark.parametrize('mode', ['catches_up', 'stuck', 'changed'])
def test_small_skew_needs_actual_catchup(case, monkeypatch, mode):
    c = case
    tick = [0.]
    monkeypatch.setattr(rr.time, 'monotonic', lambda: tick[0])
    monkeypatch.setattr(rr, 'now', lambda: datetime.fromisoformat(NOW) + timedelta(
        seconds=tick[0] if mode != 'stuck' else 0))

    def pause(seconds):
        tick[0] += seconds
        if mode == 'changed':
            write(c.proof, dict(c.receipt, received_at=NOW))

    monkeypatch.setattr(rr.time, 'sleep', pause)
    if mode == 'catches_up':
        assert rr.finish(c.base, c.other)['status'] == 'would_finalize'
    else:
        with pytest.raises(ValueError):
            rr.finish(c.base, c.other)
    assert 0 < tick[0] <= .251 and c.pending.exists()


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux process locks')
@pytest.mark.parametrize('name', ['direct.lock', 'backup.lock', 'reconciliation.lock'])
def test_busy_and_midnight_resume(case, name):
    import fcntl
    c = case
    file = (c.base if name == 'direct.lock' else c.ops)/name
    write(c.source.parent/'response.json', dict(job=c.job, pointer=c.pointer, receipt=c.receipt))
    with file.open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            direct.main()
        assert c.pending.exists()
    direct.main()
    assert not c.pending.exists()


@pytest.mark.parametrize('bad', ['publish', 'restore', 'wrong_id', 'wrong_digest', 'missing_date', 'foreign', 'none'])
def test_next_scheduled_pass(case, monkeypatch, bad):
    import subprocess
    from deploy.topton import check_shadow_cycles as checks

    c = case
    day = '2026-03-09'
    target = '2026-03-06'
    close = '2026-03-05'
    start = datetime.fromisoformat(day + 'T04:00:00+03:00')
    monkeypatch.setattr(br, 'now', lambda: start)
    # No market/backup calls or ready event, including when a same-day trigger wakes up.
    before = tree(c.ops)
    with pytest.raises(ValueError, match='unconfirmed'):
        br.cycle()
    assert market_events.edition(datetime.fromisoformat(NOW), None, None) is None
    token = rr.finish(c.base, c.other)['token']
    rr.finish(c.base, c.other, token)
    assert tree(c.ops) == before
    assert market_events.edition(start, None, None) is None
    monkeypatch.setattr(br, 'now', lambda: start.replace(hour=10))
    with pytest.raises(ValueError, match='window'):
        br.cycle()
    monkeypatch.setattr(br, 'now', lambda: start)
    # Simulate the shell's daily lock/edition check and the immutable prepared file.
    calls = []
    actual = b'{"version":8,"tables":{"example":[1,2,3]}}'
    ref = dict(snapshot=8, periods=dict.fromkeys(br.TABLES, target), issues=0, status='ok',
               verified_at=start.isoformat(), fingerprint=rr.sha(actual))
    prepared = dict(snapshot='e'*64, version=8, fingerprint=ref['fingerprint'], prepared_at=start.isoformat())
    published = dict(prepared, verified_at=start.isoformat())

    def command(*args, **kw):
        if args[2] == '--daily':
            if direct.read(c.ops/'refresh.json') != ref:
                calls.append('load')
                write(c.ops/'refresh.json', ref)
        elif args[2] == 'refresh':
            if not (c.ops/'prepared.json').exists():
                calls.append('prepare')
                write(c.ops/'prepared.json', prepared)
        else:
            assert args[2] == 'publish'
            if bad == 'publish' and 'failed' not in calls:
                calls.append('failed')
                raise subprocess.CalledProcessError(1, args)
            calls.append('publish')
            write(c.ops/'published.json', published)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(br, 'call', command)
    if bad == 'publish':
        with pytest.raises(subprocess.CalledProcessError):
            br.cycle()
        assert direct.read(c.ops/'published.json')['version'] == 7
        with pytest.raises(ValueError):
            market_events.edition(start, None, None)
    assert br.cycle() == br.cycle() == 0
    assert [s for s in calls if s != 'failed'] == ['load', 'prepare', 'publish']
    assert not br.receipt().exists()
    calendars = {name: [close, target] for name in br.TABLES}
    observed = {name: [close, target] for name in br.TABLES}
    if bad == 'missing_date':
        observed['bonds'] = [target]
    restored = dict(snapshot='a'*64 if bad == 'wrong_id' else prepared['snapshot'],
                    log='Verified ' + published['snapshot'], expected=actual,
                    actual=b'other' if bad == 'wrong_digest' else actual, returncode=int(bad == 'restore'))
    proof = dict(session=day, snapshot=8, projects=6, sha256='d'*64, shadow_only=True,
                 received_at=(start + timedelta(hours=5)).isoformat())
    audit = dict(session=day, snapshot=8, backup=published['snapshot'], market_period=target, receipt=proof,
                 market_aligned=True, production_approved=False, components=dict.fromkeys(c.rows))
    args = dict(session=day, previous='2026-03-04', previous_version=7, calendars=calendars,
                observed=observed, refresh=ref,
                published=published, restored=restored, delivery=audit,
                receiver=proof if bad != 'foreign' else dict(proof, sha256='1'*64))
    if bad in ('wrong_id', 'restore', 'wrong_digest', 'foreign'):
        with pytest.raises(ValueError):
            checks.catchup(**args)
    else:
        result = checks.catchup(**args)
        assert result['complete'] == (bad != 'missing_date')
        if bad == 'missing_date':
            assert result['missing']['bonds'] == [close]


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux process locks')
def test_operator_cli_no_writes_without_token(case, monkeypatch, capsys):
    c = case
    argv = ['receipt_recovery.py', '--evidence', str(c.other)]
    monkeypatch.setattr(sys, 'argv', argv)
    snapshot = tree(c.tmp_path)
    rr.main()
    preview = json.loads(capsys.readouterr().out)
    assert tree(c.tmp_path) == snapshot and preview['status'] == 'would_finalize'
    monkeypatch.setattr(sys, 'argv', argv + ['--apply', preview['token']])
    rr.main()
    assert json.loads(capsys.readouterr().out)['status'] == 'completed'
    after = tree(c.tmp_path)
    rr.main()
    assert tree(c.tmp_path) == after


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux process locks')
def test_send_once_persist_response_then_restart_over_midnight(case, monkeypatch):
    c = case
    c.pending.rename(c.tmp_path/'synthetic-job.json')
    # A previous delivery has a different input selection.
    old = direct.read(c.base/'delivered-shadow.json')
    old['inputs']['calendar_pending'] = True
    write(c.base/'delivered-shadow.json', old)
    calls = []

    def sent(folder):
        assert c.pending.exists() and folder == c.job['folder']
        calls.append(folder)
        return [dict(c.receipt, reused=False)]

    monkeypatch.setattr(direct, 'inputs', lambda: c.meta)
    monkeypatch.setattr(direct, 'direct', sent)
    monkeypatch.setattr(direct.subprocess, 'check_output', lambda *a, **k: json.dumps(
        dict(snapshot=7, release_day=c.day, folder=c.job['folder'])))
    monkeypatch.setattr(rr, 'now', lambda: datetime.fromisoformat(NOW))
    with pytest.raises(ValueError, match='clock'):
        direct.main()
    assert c.pending.exists() and (c.source.parent/'response.json').exists()
    monkeypatch.setattr(rr, 'now', lambda: datetime.fromisoformat('2026-03-06T00:01:00+03:00'))
    monkeypatch.setattr(direct, 'inputs', lambda: pytest.fail('must use stored session'))
    direct.main()
    assert len(calls) == 1 and not c.pending.exists()
    assert direct.read(c.base/'delivered-shadow.json')['receipts'][0]['received_at'] == c.receipt['received_at']


def test_corrupt_previous_or_active_reconciliation(case):
    c = case
    write(c.ops/'bond-recovery.json', {'status': 'waiting_for_reconciliation'})
    with pytest.raises(ValueError, match='reconciliation'):
        rr.finish(c.base, c.other)
    write(c.ops/'bond-recovery.json', {'status': 'backup_verified'})
    write(c.base/c.old['folder']/c.day/'latest.json', c.pointer)
    with pytest.raises((FileNotFoundError, ValueError)):
        rr.finish(c.base, c.other)
    assert c.pending.exists()
