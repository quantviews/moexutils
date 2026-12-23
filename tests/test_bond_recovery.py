from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys

import pytest
import requests

from deploy.topton import bond_recovery as br, market_dag, recheck_bond as rb
from moexutils import iss


@pytest.fixture()
def incident(tmp_path, monkeypatch):
    monkeypatch.setattr(br, 'OPS', tmp_path)
    monkeypatch.setattr(market_dag, 'OPS', tmp_path)
    end = datetime(2026, 12, 23, 4, 11)
    monkeypatch.setattr(br, 'now', lambda: end.replace(tzinfo=br.MSK) + timedelta(minutes=15))
    run = tmp_path/'refresh.ABC12345'
    run.mkdir()
    (tmp_path/'enable-bond-recovery').touch()
    (tmp_path/'refresh.pending').write_text(str(run))
    (run/'before').write_text('38940\n')
    (run/'dumps').mkdir()
    (run/'dumps/db.dump').write_bytes(b'dump')
    (run/'update.log').write_text("[WARN] Bond size sources disagree for 1 bonds: ['RU000A10G8B8']")
    br.save(tmp_path/'refresh.json', dict(snapshot=38940, fingerprint='a'*64))
    br.save(tmp_path/'published.json', dict(version=38940, fingerprint='a'*64, snapshot='b'*64))
    actual = dict(version=39613, snapshots=[38940, 39613], findings=['qc']*9)
    br.save(run/'actual.json', actual)
    dates = dict.fromkeys(br.TABLES, '2026-12-22')
    latest = (end - timedelta(minutes=11), end, 'update', 'error', 1, 9)
    pin = br.identity(run, actual, dates, latest)
    state = dict(identity=pin, status='waiting_for_reconciliation', events=[], attempts=[], proofs=[],
                 run_id=pin['inputs']['update.log'], period=dates['bonds'], original='bond_size',
                 day='2026-12-23', version=39613, deadline='2026-12-23T06:21:00+03:00')
    br.save(br.receipt(), state)
    return run, actual, dates, latest


@pytest.mark.parametrize('period,code,stored,reference', [
    ('2026-12-21', 'RU000A10G6E6', 40000000, 50000000),
    ('2026-12-22', 'RU000A10G8B8', 364277, 3000000),
])
def test_incidents(monkeypatch, period, code, stored, reference):
    assert rb.failed_bond(f"[WARN] Bond size sources disagree for 1 bonds: ['{code}']") == code
    monkeypatch.setattr(iss, 'security_description', lambda *a, **k: dict(SECID=code, ISSUESIZE=stored))

    class Response:
        def get(self, *args, **kwargs):
            return self

        def raise_for_status(self):
            pass

        def json(self):
            return {'securities': dict(columns=['SECID', 'ISSUESIZE', 'ISSUESIZEPLACED'], data=boards)}

    for boards in ([], [[code, reference, stored]], [[code, stored, stored], [code, None, stored]],
                   [[code, stored, stored], ['other', stored, stored]]):
        with pytest.raises(rb.Unconfirmed):
            rb.confirm(code, stored, Response())
    boards = [[code, stored, reference]]
    rb.confirm(code, stored, Response())


@pytest.mark.parametrize('card', [{}, dict(SECID='x', ISSUESIZE=11), dict(SECID='y', ISSUESIZE=10), None])
def test_card(monkeypatch, card):
    def lookup(*a, **k):
        if card is None:
            raise requests.Timeout()
        return card
    monkeypatch.setattr(iss, 'security_description', lookup)
    with pytest.raises(ValueError):
        rb.confirm('x', 10, None)
    for value in (0, -1, 0.1, float('inf')):
        with pytest.raises(ValueError):
            rb.confirm('x', value, None)


@pytest.mark.parametrize('change', ['log', 'before', 'version', 'history', 'period', 'prior',
                                    'warning', 'inputs', 'QC', 'marker'])
def test_frozen_inputs(incident, change):
    run, actual, dates, latest = incident
    state = br.read(br.receipt())
    state['attempts'].append(dict(slot=1))
    br.save(br.receipt(), state)
    br.guard(*incident)
    if change == 'period':
        dates['bonds'] = '2026-12-21'
    elif change == 'version':
        actual['version'] += 1
    elif change == 'history':
        actual['snapshots'].pop(0)
    elif change == 'warning':
        latest = (*latest[:4], 2, 9)
    elif change == 'QC':
        actual['findings'].pop()
    else:
        path = dict(inputs=run/'dumps/db.dump', log=run/'update.log', prior=run.parent/'published.json',
                    marker=run.parent/'refresh.pending', before=run/'before')[change]
        path.write_text('{}')
    with pytest.raises((KeyError, ValueError)):
        br.guard(run, actual, dates, latest)


def test_backoff_restart(incident, monkeypatch):
    state = br.read(br.receipt())
    start = br.now() - timedelta(minutes=15)
    assert br.slot(state, start) == (0, 900)
    monkeypatch.setattr(br, 'call', lambda *a: subprocess.CompletedProcess(a, 75))
    for minutes in (15, 30, 60):
        monkeypatch.setattr(br, 'now', lambda: start + timedelta(minutes=minutes))
        assert br.cycle() > 0
    monkeypatch.setattr(br, 'now', lambda: start + timedelta(minutes=120))
    with pytest.raises(ValueError):
        br.cycle()
    assert len(br.read(br.receipt())['attempts']) == 4
    with pytest.raises(ValueError):
        br.cycle()
    assert (br.OPS/'refresh.pending').exists()
    assert br.read(br.receipt())['status'] == 'reconciliation_failed'


def test_late_restart_and_session_change(incident, monkeypatch):
    assert br.slot(br.read(br.receipt()), br.now() + timedelta(minutes=55)) == (3, 0)
    tomorrow = br.now() + timedelta(days=1)
    monkeypatch.setattr(br, 'now', lambda: tomorrow)
    with pytest.raises(ValueError):
        br.cycle()


@pytest.mark.skipif(sys.platform == 'win32', reason='Linux deployment flock')
def test_competing_process(incident):
    with br.exclusive():
        with pytest.raises(BlockingIOError):
            with br.exclusive():
                pytest.fail('competing writer')


def accept(run, version):
    state = br.read(br.receipt())
    if version == 39613:
        (br.OPS/'refresh.pending').rename(run/'completed')
    else:
        run = run/'recheck'
        run.mkdir()
        (run/'completed').touch()
        br.save(run/'actual.json', dict(version=version))
    ref = dict(snapshot=version, fingerprint=br.digest(run/'actual.json'), issues=9, status='issues',
               periods=dict.fromkeys(br.TABLES, state['period']), verified_at=br.now().isoformat(),
               recovery=dict(security='RU000A10G8B8', log_sha256=state['run_id'], previous_snapshot=39613))
    br.save(run/'verified.json', ref)
    br.save(br.OPS/'refresh.json', ref)


@pytest.mark.parametrize('failure', ['prepare', 'publish', 'restore', 'final_restore', 'wrong_id', 'none'])
def test_resume_and_event_gate(incident, failure, monkeypatch):
    run = incident[0]
    calls = []

    def fake(*args, **kwargs):
        ref = br.read(br.OPS/'refresh.json')
        action = {'market-restore.sh': 'restore', 'record_recheck.py': 'record'}.get(Path(args[1]).name, args[2])
        calls.append(action)
        if (action == failure and calls.count(action) == 1) or (
                failure == 'final_restore' and action == 'restore' and calls.count(action) == 2):
            raise subprocess.CalledProcessError(1, args)
        if action == '--recheck-bond':
            accept(run, 39613)
        elif action == 'record':
            accept(run, 39615)
        elif action == 'prepare':
            br.save(br.OPS/'prepared.json', dict(version=ref['snapshot'], fingerprint=ref['fingerprint'],
                                                snapshot=str(ref['snapshot']).zfill(64), verified_at=ref['verified_at']))
        elif action == 'publish':
            br.save(br.OPS/'published.json', br.read(br.OPS/'prepared.json'))
        elif action == 'restore':
            sid = 'other' if failure == 'wrong_id' and calls.count(action) == 1 else args[3]
            return subprocess.CompletedProcess(args, 0, stdout=f'Verified {sid}')
        else:
            pytest.fail(action)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(br, 'call', fake)
    if failure != 'none':
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            br.cycle()
        assert br.read(br.receipt())['status'] == 'backup_failed'
        stage = 'restore' if failure in ('wrong_id', 'final_restore') else failure
        assert br.read(br.receipt())['events'][-1]['stage'] == stage
        with pytest.raises(ValueError):
            market_dag.backup(market_dag.market('2026-12-22', '2026-12-23'))
    assert br.cycle() == 0
    count = len(calls)
    assert br.cycle() == 0 and len(calls) == count
    assert calls.count('--recheck-bond') == calls.count('record') == 1
    assert calls.count('publish') == 2 + int(failure == 'publish')
    assert market_dag.backup(market_dag.market('2026-12-22', '2026-12-23'))['version'] == 39615


def test_traceback_blocks_reconciliation(incident):
    log = (incident[0]/'update.log').read_text() + '\nTraceback (most recent call last):'
    with pytest.raises(ValueError):
        rb.failed_bond(log)


def test_reference_cutoff_and_multiple_candidates():
    import duckdb

    with duckdb.connect() as db:
        db.execute("create schema lake")
        db.execute("create table lake.stock_refdata(secid varchar, date date, issuesize bigint)")
        db.execute("create table lake.bonds_securities(secid varchar, issuesize bigint)")
        db.execute("insert into lake.bonds_securities values ('RU000A10G8B8', 364277), ('other', 1)")
        db.execute("""insert into lake.stock_refdata values
                   ('RU000A10G8B8','2026-12-02',3000000),
                   ('RU000A10G8B8','2026-12-23',364277)""")
        assert rb.disputed_size(db, 'RU000A10G8B8', '2026-12-22') == 364277
        with pytest.raises(ValueError):
            rb.disputed_size(db, 'RU000A10G8B8', '2026-12-23')
        db.execute("insert into lake.stock_refdata values ('other','2026-12-22',2)")
        with pytest.raises(ValueError):
            rb.disputed_size(db, 'RU000A10G8B8', '2026-12-22')


def test_terminal_guard_failure_and_control_center(incident, monkeypatch):
    from moexutils.control_center import shadow_reconciliation

    monkeypatch.setattr(br, 'call', lambda *args: subprocess.CompletedProcess(args, 1))
    with pytest.raises(subprocess.CalledProcessError):
        br.cycle()
    report = shadow_reconciliation(br.receipt())
    assert report['consumer'] == 'unverified' and report['status'] == 'reconciliation_failed'
    assert report['period'] == '2026-12-22' and len(report['attempts']) == 1
    assert 'identity' not in report and 'proofs' not in report
    with pytest.raises(ValueError):
        br.cycle()


def test_interrupted_attempt_not_repeated(incident, monkeypatch):
    def interrupted(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(br, 'call', interrupted)
    with pytest.raises(KeyboardInterrupt):
        br.cycle()
    assert br.cycle() == 900
    assert len(br.read(br.receipt())['attempts']) == 1


def test_reject_bypassed_recheck(incident):
    accept(incident[0], 39613)
    with pytest.raises(ValueError, match='reserved'):
        br.cycle()
    assert br.read(br.receipt())['status'] == 'reconciliation_failed'


def test_isolated_event_import(tmp_path):
    for module in (br, market_dag):
        path = Path(module.__file__)
        (tmp_path/path.name).write_bytes(path.read_bytes())
    subprocess.run([sys.executable, '-I', '-c',
                    "import sys; sys.path.insert(0, '.'); import market_dag; "
                    "from bond_recovery import verified, activation_baseline"], cwd=tmp_path, check=True)


def test_activation_pins_only_previously_verified_manual_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(br, 'OPS', tmp_path)
    monkeypatch.setattr(market_dag, 'OPS', tmp_path)
    monkeypatch.setattr(br, 'call', lambda *a, **k: pytest.fail('must not republish'))
    ref = dict(snapshot=12, fingerprint='a'*64, status='issues', issues=9, verified_at=br.now().isoformat(),
               periods=dict.fromkeys(br.TABLES, '2026-12-22'),
               recovery=dict(reason='bond_size', previous_snapshot=10))
    doc = dict(snapshot='b'*64, version=12, fingerprint='a'*64, verified_at=ref['verified_at'])
    br.save(tmp_path/'refresh.json', ref)
    br.save(tmp_path/'published.json', doc)
    flag = tmp_path/'enable-bond-recovery'
    flag.write_text(br.digest(tmp_path/'refresh.json') + ' ' + br.digest(tmp_path/'published.json'))
    stamp = dict(version=12, fingerprint='a'*64)
    assert market_dag.backup(stamp)['backup'] == doc['snapshot']
    assert br.cycle() == 0
    br.save(tmp_path/'published.json', dict(doc, snapshot='c'*64))
    with pytest.raises(FileNotFoundError):
        market_dag.backup(stamp)
    ref['recovery']['automatic'] = True
    br.save(tmp_path/'refresh.json', ref)
    flag.write_text(br.digest(tmp_path/'refresh.json') + ' ' + br.digest(tmp_path/'published.json'))
    with pytest.raises(FileNotFoundError):
        market_dag.backup(stamp)
    flag.rename(tmp_path/'paused')
    with pytest.raises(FileNotFoundError):
        market_dag.backup(stamp)
