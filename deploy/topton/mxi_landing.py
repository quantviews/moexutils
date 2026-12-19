"""Receive one frozen MXI decision in a separate, append-only TOPTON directory."""
import argparse
import base64
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import polars as pl

if __package__:
    from .session_shadow import decision_at, read, require, sha
else:
    from session_shadow import decision_at, read, require, sha

ROOT = Path('/data/moex/transition/mxi-shadow')
DEL = Path('observations/mxi-20261024/deliveries')
JOURNAL = Path('outputs/mxi-forward-v1')
KINDS = ('positions', 'calendar', 'tradable')
FILES = {'pointer.json', 'status.json', 'event.json', 'decision.json'} | {k+'.parquet' for k in KINDS}


def bundle(data, journal, day):
    audit = decision_at(data, journal, day)
    folder = data/DEL/str(day)
    events = [f for f in (journal/'events').glob('*.json')
              if read(f).get('decision_sha256') == audit['decision'] and read(f)['status'] == 'signal_recorded']
    require(len(events) == 1, 'Expected one frozen event')
    paths = {f: folder/f for f in FILES - {'event.json', 'decision.json'}}
    paths.update({'decision.json': journal/'decisions'/f'{day}.json', 'event.json': events[0]})
    for k in KINDS:
        digest = sha(paths[k+'.parquet'])
        require(sha(journal/'inputs'/(digest+'.parquet')) == digest, 'Journal mismatch')
    return {k: v.read_bytes() for k, v in paths.items()}


def paths(day, files):
    require(set(files) == FILES, 'Invalid file set')
    folder = DEL/str(day)
    result = {folder/f: files[f] for f in FILES - {'decision.json', 'event.json'}}
    result[JOURNAL/'decisions'/f'{day}.json'] = files['decision.json']
    result[JOURNAL/'events'/f'{day}.json'] = files['event.json']
    for k in KINDS:
        raw = files[k+'.parquet']
        result[JOURNAL/'inputs'/(hashlib.sha256(raw).hexdigest()+'.parquet')] = raw
    result[Path('reports/mxi-forward-input/latest.json')] = files['pointer.json']
    result[Path('reports/mxi-forward-input/status.json')] = files['status.json']
    return result


def verify(root, day):
    from moexutils.control_center import mxi_details
    audit = decision_at(root, root/JOURNAL, day)
    details = mxi_details(root, root)
    require(details['last_decision']['decision_sha256'] == audit['decision']
            and details['delivery']['published_ready'] is True
            and details['delivery']['session_date'] == details['input_session'] == str(day)
            and all(details['checksums'].values()), 'Delivery inconsistent')
    return audit


def market_check(con, root, day):
    """Audit the copy against the last pre-cutoff snapshot, never re-date its arrival."""
    receipt = accepted(root, day)
    audit = receipt['audit']
    folder = root/str(day)/DEL/str(day)
    calendar = pl.read_parquet(folder/'calendar.parquet')['date'].to_list()
    previous = max(d for d in calendar if d < day)
    require(str(previous) == audit['last_positions'], 'Missing last MXI positions')
    cutoff = datetime.fromisoformat(audit['cutoff'])
    sid = con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake') "
                      "WHERE snapshot_time<=?::TIMESTAMPTZ", [cutoff]).fetchone()[0]
    require(type(sid) is int, 'No pre-cutoff snapshot')
    version = f' AT (VERSION => {sid})'
    start, end, status, issues = con.execute(
        'SELECT run_id,finished,status,issues FROM lake.update_runs'+version+
        " WHERE mode='update' ORDER BY run_id DESC LIMIT 1").fetchone()
    require(previous < start.date() and start <= end < cutoff.replace(tzinfo=None)
            and status in ('ok', 'issues'), 'No completed update between sessions')
    findings = con.execute('SELECT count(*) FROM lake.quality_log'+version+' WHERE run_id=?', [start]).fetchone()[0]
    require(findings == issues, 'Quality count mismatch')
    positions = pl.read_parquet(folder/'positions.parquet')
    stored = con.execute('SELECT date,asset,is_fiz,open_position_long,open_position_short '
                         'FROM lake.futures_open_positions'+version+" WHERE asset='MXI' AND date>=?",
                         [positions['date'].min()]).pl()
    require(positions.sort('date', 'is_fiz').equals(stored.sort('date', 'is_fiz')), 'MXI positions mismatch')
    received = datetime.fromisoformat(receipt['received_at'])
    return dict(session=str(day), snapshot=sid, rows=stored.height, decision=audit['decision'],
                pointer=audit['pointer'], source_available_at=audit['available_at'],
                received_at=receipt['received_at'], received_by_cutoff=received <= cutoff,
                autonomous=False, nightly_started=start.isoformat(), issues=issues)


def accepted(root, day):
    folder = root/str(day)
    receipt = read(folder/'receipt.json')
    require(receipt['session'] == str(day) and receipt['audit'] == verify(folder, day),
            'MXI audit changed')
    actual = {f.relative_to(folder).as_posix(): sha(f) for f in folder.rglob('*')
              if f.is_file() and f != folder/'receipt.json'}
    require(receipt['files'] == actual, 'Corrupt landing')
    return receipt


def private_root(root):
    os.umask(0o077)
    root.mkdir(exist_ok=True, mode=0o700)
    require(root.resolve() == root and not root.stat().st_mode & 0o077
            and root.stat().st_uid == os.getuid(), 'Unsafe destination')


def receive(root, day, files):
    import fcntl
    private_root(root)
    with (root/'receive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        content = paths(day, files)
        hashes = {p.as_posix(): hashlib.sha256(raw).hexdigest() for p, raw in content.items()}
        dest = root/str(day)
        if dest.exists():
            receipt = accepted(root, day)
            require(hashes == receipt['files'], 'Conflicting version for same session')
            return receipt
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)/'new'
            for rel, raw in content.items():
                target = stage/rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            audit = verify(stage, day)
            receipt = dict(session=str(day), audit=audit, files=hashes, source='Windows',
                           received_at=datetime.now(timezone.utc).isoformat(), autonomous=False)
            require(datetime.fromisoformat(audit['recorded_at']) <= datetime.fromisoformat(receipt['received_at']),
                    'Future decision')
            (stage/'receipt.json').write_text(json.dumps(receipt, sort_keys=True))
            stage.rename(dest)
        return accepted(root, day)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('day', type=date.fromisoformat)
    parser.add_argument('--receive', action='store_true')
    args = parser.parse_args()
    if args.receive:
        doc = json.loads(sys.stdin.buffer.read(32*1024*1024))
        files = {k: base64.b64decode(v, validate=True) for k, v in doc.items()}
        print(json.dumps(receive(ROOT, args.day, files)))
        return
    data = Path(os.environ.get('MOEX_DATA_ROOT', 'F:/moex-data'))
    journal = Path(__file__).resolve().parents[3]/'futures-analytics'/JOURNAL
    files = bundle(data, journal, args.day)
    payload = json.dumps({k: base64.b64encode(v).decode() for k, v in files.items()}).encode()
    command = 'cd /data/moex/transition && env/bin/python mxi_landing.py --receive '+str(args.day)
    receipt = json.loads(subprocess.check_output(
        ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', 'topton', command],
        input=payload, timeout=120))
    expected = {p.as_posix(): hashlib.sha256(v).hexdigest() for p, v in paths(args.day, files).items()}
    require(receipt['files'] == expected and receipt['audit'] == decision_at(data, journal, args.day),
            'Wrong TOPTON receipt')
    print(args.day, receipt['received_at'], receipt['audit']['rows'], 'verified')


if __name__ == '__main__':
    main()
