"""One-off recovery after --recheck-bond and verified pre-repair NAS snapshot."""
import json
import os
import subprocess
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def check(ok):
    if not ok:
        raise ValueError('Shadow recovery condition not satisfied')


def merge_checks(fresh, original):
    import polars as pl
    # Carry forward the overnight comparison to prior margin parameters.
    # A new parameter download would compare against a different baseline.
    prior = original.filter(pl.col('check') == 'perpetual_parameter_changed')
    result = pl.concat([fresh, prior])
    check(sorted(result.rows()) == sorted(original.rows()) and result.height > 0)
    return result


def main():
    import fcntl
    from moexutils import lake, quality
    from recheck_bond import recheck

    os.umask(0o077)
    ops = Path('/data/moex/ops')
    market = ops.parent / 'market'
    check(Path.cwd() == market/'finance/moexutils' and Path(lake.DATA_ROOT) == market/'data')
    check(not (market/'data/nightly-writer').exists() and os.environ.get('MOEX_NO_NOTIFY') == '1')
    locks = []
    for path in (ops.parent/'transition/direct.lock', ops/'backup.lock'):
        locks.append(path.open('a'))
        fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(not (ops/'refresh.pending').exists() and not (ops.parent/'transition/pending-shadow.json').exists())
    ref, backup = read(ops/'refresh.json'), read(ops/'published.json')
    check(ref['snapshot'] == backup['version'] and ref['fingerprint'] == backup['fingerprint'])
    check(backup['snapshot'] == sys.argv[1] and ref['recovery']['reason'] == 'bond_size')
    run, = (p.parent for p in ops.glob('refresh.*/verified.json') if read(p) == ref)
    before = read(run/'actual.json')
    check(sha256((run/'actual.json').read_bytes()).hexdigest() == ref['fingerprint'])
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        status, count, warnings = con.execute(
            "select status,issues,warnings from lake.update_runs order by run_id desc limit 1").fetchone()
        prior = con.execute('select "check", object, detail from lake.quality_log '
                            'where run_id=(select max(run_id) from lake.update_runs)').pl()
    day, = set(ref['periods'].values())
    detail = recheck(run, day, before, ref['periods'], status, warnings)
    check(detail['security'] == ref['recovery']['security'] and detail['log_sha256'] == ref['recovery']['log_sha256'])
    started = datetime.now()
    div = run/'dividends'
    findings = merge_checks(quality.data_quality_report(
        days=30, div_folder=str(div) if div.is_dir() else None, div_days=120, check_iss=False), prior)
    check(count == findings.height == ref['issues'])
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        check(con.execute("select max(snapshot_id) from ducklake_snapshots('lake')").fetchone()[0] == ref['snapshot'])
    print('QC verified', count, flush=True)
    if sys.argv[2:] != ['--record']:
        return
    if os.environ.get('MOEX_AUTO_BOND') == '1':
        from bond_recovery import accepted, receipt
        state = read(receipt())
        check((ops/'enable-bond-recovery').is_file() and accepted(state) == ref
              and datetime.now().hour < 9 and state['day'] == str(datetime.now().date())
              and state['proofs'] == [{k: backup[k] for k in ('snapshot', 'version', 'fingerprint')}])
    audit = run/'recheck'
    audit.mkdir()
    with (ops/'refresh.pending').open('x') as pending:
        pending.write(str(audit) + '\n')
    quality.record_run(started, 'recheck', [], findings, 0)
    subprocess.run([sys.executable, str(market/'compare_lake.py'), str(audit/'actual.json')], check=True)
    after = read(audit/'actual.json')
    changed = {k for k in before['tables'].keys() | after['tables'].keys()
               if before['tables'].get(k) != after['tables'].get(k)}
    check(changed == {'update_runs', 'quality_log'} and before['findings'] == after['findings'])
    check(before['pins'] == after['pins'] and set(before['snapshots']) < set(after['snapshots']))
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        check(con.execute("select mode,status,warnings,issues from lake.update_runs order by run_id desc limit 1")
              .fetchone() == ('recheck', 'issues', 0, count))
    ref['recovery']['previous_snapshot'] = ref['snapshot']
    ref.update(snapshot=after['version'], verified_at=datetime.now().astimezone().isoformat(),
               fingerprint=sha256((audit/'actual.json').read_bytes()).hexdigest())
    (audit/'verified.json').write_text(json.dumps(ref))
    (audit/'latest.tmp').write_text(json.dumps(ref))
    (audit/'latest.tmp').replace(ops/'refresh.json')
    (ops/'refresh.pending').rename(audit/'completed')
    print('QC recorded', ref['snapshot'], flush=True)


if __name__ == '__main__':
    main()
