"""Opt-in shadow recovery. Use the existing service and publisher only."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


OPS = Path('/data/moex/ops')
MSK = timezone(timedelta(hours=3))
DELAYS = (15, 30, 60, 120)
TABLES = ('stocks_adjusted', 'bonds', 'indexes', 'futures')


def now():
    return datetime.now(MSK)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, doc):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(doc, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    if os.name == 'posix':
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def receipt():
    return OPS/'bond-recovery.json'


def emit(state, status, reason=''):
    event = dict(at=now().isoformat(), status=status, reason=reason,
                 stage=state.get('stage', 'reconcile'),
                 attempt=len(state['attempts']), version=state.get('version'))
    state.update(status=status)
    state['events'].append(event)
    save(receipt(), state)
    # Sanitized journal for the Infrastructure collector. No private paths/logs.
    print(json.dumps(dict(event, project='moexutils', scope='shadow',
                          period=state.get('period'), run_id=state['run_id'],
                          original=state['original'], consumer='unverified')), flush=True)


def inputs(run):
    files = [run/'before', run/'update.log']
    if (run/'dividend-input.json').exists():
        files.append(run/'dividend-input.json')
    for folder in ('series', 'dumps', 'dividends'):
        files.extend(p for p in (run/folder).rglob('*') if p.is_file())
    require(any(p.suffix == '.dump' for p in files), 'missing dump')
    require(not any(p.is_symlink() for p in files), 'unexpected link')
    return {str(p.relative_to(run)): digest(p) for p in files}


def failed_bond(log):
    # The read-only event handler has no producer modules.
    if __package__:
        from . import recheck_bond
    else:
        import recheck_bond
    return recheck_bond.failed_bond(log)


def identity(run, actual, dates, latest):
    start, end, mode, status, warnings, issues = latest
    require(mode == 'update' and status == 'error' and warnings == 1
            and issues == len(actual['findings']), 'different failure or QC')
    require(start.date() == end.date() == now().date() and start <= end
            and end.hour < 9 and end.replace(tzinfo=MSK) <= now(), 'invalid run time')
    require(set(dates) == set(TABLES) and len(set(dates.values())) == 1
            and datetime.fromisoformat(dates['bonds']).date() < start.date(), 'period changed')
    require(run.parent == OPS and re.fullmatch(r'refresh\.[a-zA-Z0-9]{8}', run.name)
            and run.resolve() == run and (OPS/'refresh.pending').read_text().strip() == str(run)
            and not (run/'completed').exists(), 'invalid pending run')
    prior, backup = read(OPS/'refresh.json'), read(OPS/'published.json')
    before = list(map(int, (run/'before').read_text().splitlines()))
    require(before[-1] == prior['snapshot'] == backup['version']
            and prior['fingerprint'] == backup['fingerprint']
            and re.fullmatch('[a-f0-9]{64}', backup['snapshot'])
            and actual['snapshots'][:len(before)] == before
            and actual['version'] == actual['snapshots'][-1] > before[-1], 'history changed')
    return dict(run=run.name, start=start.isoformat(), finished=end.isoformat(),
                prior=digest(OPS/'published.json'), refresh=digest(OPS/'refresh.json'),
                marker=digest(OPS/'refresh.pending'), inputs=inputs(run),
                security=failed_bond((run/'update.log').read_text(encoding='utf8')),
                version=actual['version'], fingerprint=digest(run/'actual.json'),
                period=dates['bonds'], issues=issues)


def latest_run(con):
    return con.execute("select run_id, finished, mode, status, warnings, issues "
                       "from lake.update_runs order by run_id desc limit 1").fetchone()


def guard(run, actual, dates, latest):
    state = read(receipt())
    require(state['status'] == 'waiting_for_reconciliation' and state['attempts']
            and state['identity'] == identity(run, actual, dates, latest)
            and now() < datetime.fromisoformat(state['deadline'])
            and (OPS/'enable-bond-recovery').is_file(), 'reconciliation guard failed')


def capture(run):
    # Called inside the refresh locks before returning a failed update.
    from moexutils import lake

    state = dict(run_id=digest(run/'update.log'), day=str(now().date()),
                 original='update_failed', events=[], attempts=[], proofs=[])
    emit(state, 'update_failed')
    try:
        failed_bond((run/'update.log').read_text(encoding='utf8'))
        subprocess.run([sys.executable, str(OPS.parent/'market/compare_lake.py'),
                        str(run/'actual.json')], check=True)
        with lake.session(read_only=True, initialize_if_missing=False) as con:
            dates = {t: str(con.execute(f'select max(date) from lake.{t}').fetchone()[0])
                     for t in TABLES}
            pin = identity(run, read(run/'actual.json'), dates, latest_run(con))
        end = datetime.fromisoformat(pin['finished']).replace(tzinfo=MSK)
        deadline = min(end + timedelta(minutes=130), end.replace(hour=9, minute=0, second=0, microsecond=0))
        state.update(identity=pin, period=pin['period'], version=pin['version'],
                     original='bond_size', deadline=deadline.isoformat())
        emit(state, 'waiting_for_reconciliation')
    except Exception as exc:
        emit(state, 'reconciliation_failed', type(exc).__name__)
        raise


def slot(state, stamp):
    end = datetime.fromisoformat(state['identity']['finished']).replace(tzinfo=MSK)
    due = [end + timedelta(minutes=m) for m in DELAYS]
    deadline = datetime.fromisoformat(state['deadline'])
    used = state['attempts'][-1]['slot'] if state['attempts'] else 0
    if stamp >= deadline or used >= len(due) or due[used] >= deadline or stamp < end:
        raise ValueError('reconciliation window exhausted')
    if stamp < due[used]:
        return 0, (due[used] - stamp).total_seconds()
    # Coalesce elapsed slots after a restart. Never replay a reserved request.
    return sum(t <= stamp for t in due), 0


def matches(doc, ref):
    return (doc.get('version') == ref['snapshot'] and doc.get('fingerprint') == ref['fingerprint']
            and bool(re.fullmatch('[a-f0-9]{64}', doc.get('snapshot', ''))))


def accepted(state):
    pin = state['identity']
    run = OPS/pin['run']
    ref = read(OPS/'refresh.json')
    require(not (OPS/'refresh.pending').exists() and inputs(run) == pin['inputs']
            and ref['recovery']['log_sha256'] == state['run_id']
            and ref['recovery']['security'] == pin['security']
            and ref['periods'] == dict.fromkeys(TABLES, pin['period'])
            and ref['issues'] == pin['issues'] and ref['status'] == 'issues', 'receipt changed')
    if ref['snapshot'] != pin['version']:
        require(ref['recovery']['previous_snapshot'] == pin['version'] and state['proofs']
                and state['proofs'][0]['version'] == pin['version'], 'unverified original')
        run = run/'recheck'
    else:
        require(ref['fingerprint'] == pin['fingerprint'], 'original changed')
    require((run/'completed').exists() and read(run/'verified.json') == ref
            and digest(run/'actual.json') == ref['fingerprint'], 'incomplete recovery')
    return ref

def call(*args, **kwargs):
    return subprocess.run(list(map(str, args)), **kwargs)


def backup_stage(state, name):
    state['stage'] = name
    save(receipt(), state)


def verify_backup(state, ref):
    script = OPS/'market-backup.sh'
    previous = read(OPS/'published.json')
    if not matches(previous, ref):
        if not state['proofs']:
            require(digest(OPS/'published.json') == state['identity']['prior'], 'prior backup changed')
        else:
            require(all(previous.get(k) == v for k, v in state['proofs'][-1].items())
                    and previous['version'] < ref['snapshot'], 'unexpected NAS predecessor')
        if not (OPS/'prepared.json').exists() or not matches(read(OPS/'prepared.json'), ref):
            backup_stage(state, 'prepare')
            call('bash', script, 'prepare', check=True)
        require(matches(read(OPS/'prepared.json'), ref), 'prepared edition changed')
        backup_stage(state, 'publish')
        call('bash', script, 'publish', check=True)
    doc = read(OPS/'published.json')
    require(matches(doc, ref) and read(OPS/'refresh.json') == ref, 'publication changed')
    sid = doc['snapshot']
    proof = dict(version=doc['version'], fingerprint=doc['fingerprint'], snapshot=sid)
    if proof in state['proofs']:
        return sid
    require(not any(p['version'] == doc['version'] for p in state['proofs']), 'NAS ID changed')
    backup_stage(state, 'restore')
    result = call('bash', OPS/'market-restore.sh', 'nas', sid, ref['fingerprint'],
                  check=True, stdout=subprocess.PIPE, text=True)
    require(f'Verified {sid}' in result.stdout.splitlines()
            and doc == read(OPS/'published.json') and ref == read(OPS/'refresh.json')
            and not (OPS/'refresh.pending').exists(), 'invalid NAS proof')
    state['proofs'].append(proof)
    save(receipt(), state)
    return sid


def finish(state):
    ref = accepted(state)
    state['version'] = ref['snapshot']
    if state['status'] == 'waiting_for_reconciliation':
        require(state['attempts'] and state['attempts'][-1].get('code', 0) == 0, 'no reserved attempt')
        emit(state, 'recovered')
    sid = verify_backup(state, ref)
    if ref['snapshot'] == state['identity']['version']:
        # Same PR #11 QC procedure, including its independent live check.
        require(now().date().isoformat() == state['day'] and now().hour < 9
                and (OPS/'enable-bond-recovery').is_file(), 'manual QC required')
        backup_stage(state, 'record_qc')
        try:
            call(sys.executable, OPS/'record_recheck.py', sid, '--record', check=True)
        except subprocess.CalledProcessError:
            emit(state, 'reconciliation_failed', 'QC recheck failed')
            raise
        ref = accepted(state)
        require(ref['snapshot'] > state['version'], 'missing QC edition')
        state['version'] = ref['snapshot']
        save(receipt(), state)
        verify_backup(state, ref)
    require(accepted(state) == ref and len(state['proofs']) == 2
            and proof_matches(state, ref, read(OPS/'published.json')), 'missing proof')
    state['stage'] = 'complete'
    emit(state, 'backup_verified')


def step(state):
    if state['status'] == 'backup_verified':
        ref = accepted(state)
        require(verified(state, ref, read(OPS/'published.json')), 'receipt drift')
        return 0
    if state['status'] not in ('waiting_for_reconciliation', 'recovered', 'backup_failed'):
        raise ValueError('manual inspection required')
    if (OPS/'refresh.pending').exists():
        try:
            require(state['status'] == 'waiting_for_reconciliation', 'unexpected pending operation')
            number, wait = slot(state, now())
            if wait:
                return wait
            state['attempts'].append(dict(slot=number, started=now().isoformat()))
            save(receipt(), state)
            result = call('bash', OPS/'refresh-shadow-market.sh', '--recheck-bond', state['period'])
            state['attempts'][-1].update(finished=now().isoformat(), code=result.returncode)
            save(receipt(), state)
            if result.returncode == 75:
                emit(state, 'waiting_for_reconciliation', 'unconfirmed')
                return slot(state, now())[1] or 1
            result.check_returncode()
        except Exception as exc:
            emit(state, 'reconciliation_failed', str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
            raise
    try:
        finish(state)
    except Exception as exc:
        if state['status'] == 'reconciliation_failed':
            raise
        status = 'backup_failed' if state['status'] in ('recovered', 'backup_failed') else 'reconciliation_failed'
        emit(state, status, type(exc).__name__)
        raise
    return 0


def verified(state, ref, doc):
    return state['status'] == 'backup_verified' and proof_matches(state, ref, doc)


def proof_matches(state, ref, doc):
    return (state['version'] == ref['snapshot']
            and state['identity']['version'] == ref['recovery']['previous_snapshot']
            and state['identity']['version'] < state['version']
            and state['run_id'] == ref['recovery']['log_sha256'] and len(state['proofs']) == 2
            and state['proofs'][0]['version'] == state['identity']['version']
            and state['proofs'][0]['fingerprint'] == state['identity']['fingerprint']
            and matches(doc, ref) and state['proofs'][-1] == {
                k: doc[k] for k in ('version', 'fingerprint', 'snapshot')})


@contextmanager
def exclusive():
    import fcntl
    with (OPS/'reconciliation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def activation_baseline(ops, ref, doc):
    """Only the exact previously restored manual pair may survive activation."""
    flag = ops/'enable-bond-recovery'
    recovery = ref.get('recovery') or {}
    return (flag.is_file() and not recovery.get('automatic') and recovery.get('reason') == 'bond_size'
            and 0 < recovery.get('previous_snapshot', 0) < ref['snapshot'] and matches(doc, ref)
            and not (ops/'bond-recovery.json').exists() and not (ops/'refresh.pending').exists()
            and flag.read_text().split() == [digest(ops/'refresh.json'), digest(ops/'published.json')]
            and read(ops/'refresh.json') == ref and read(ops/'published.json') == doc)


def cycle():
    require(not (OPS.parent/'transition/pending-shadow.json').exists(), 'previous shadow delivery unconfirmed')
    require((OPS/'enable-bond-recovery').is_file(), 'automatic recovery disabled')
    state = read(receipt()) if receipt().exists() else None
    if state:
        if state['day'] == now().date().isoformat():
            return step(state)
        if state['status'] == 'waiting_for_reconciliation':
            emit(state, 'reconciliation_failed', 'session changed')
        require(state['status'] == 'backup_verified', 'unresolved previous session')
        save(OPS/('bond-recovery-' + state['day'] + '.json'), state)
    if not state and (OPS/'refresh.json').is_file():
        ref = read(OPS/'refresh.json')
        if (datetime.fromisoformat(ref['verified_at']).astimezone(MSK).date() == now().date()
                and activation_baseline(OPS, ref, read(OPS/'published.json'))):
            return 0
    # The shell repeats the window check under the writer locks.
    if now().hour >= 9:
        require((OPS/'refresh.json').is_file()
                and datetime.fromisoformat(read(OPS/'refresh.json')['verified_at']).astimezone(MSK).date()
                == now().date(), 'outside overnight window')
    result = call('bash', OPS/'refresh-shadow-market.sh', '--daily')
    if result.returncode:
        if receipt().exists() and read(receipt())['day'] == now().date().isoformat():
            return step(read(receipt()))
        result.check_returncode()
    require(not read(OPS/'refresh.json').get('recovery'), 'manual receipt, inspect before continuing')
    call('bash', OPS/'market-backup.sh', 'refresh', check=True)
    prepared = read(OPS/'prepared.json')
    published = read(OPS/'published.json')
    require(matches(prepared, read(OPS/'refresh.json')), 'stale prepared backup')
    if not all(published.get(k) == v for k, v in prepared.items()):
        call('bash', OPS/'market-backup.sh', 'publish', check=True)
    require(matches(read(OPS/'published.json'), read(OPS/'refresh.json')), 'missing publication')
    return 0


def main():
    os.umask(0o077)
    if len(sys.argv) == 3 and sys.argv[1] == 'capture':
        capture(Path(sys.argv[2]))
        return
    require(len(sys.argv) == 1, 'unexpected argument')
    while True:
        with exclusive():
            wait = cycle()
        if not wait:
            break
        time.sleep(wait)


if __name__ == '__main__':
    main()
