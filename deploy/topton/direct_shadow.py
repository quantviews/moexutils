"""Forward completed shadow envelopes to SOYO via a forced-command SSH key."""
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from .accept_shadow import verify
    from .private_cycle import ROOT, folder, read, save
    from .session_shadow import native_period
    from .shadow_time import market_source, MSK, instant
else:
    from accept_shadow import verify
    from private_cycle import ROOT, folder, read, save
    from session_shadow import native_period
    from shadow_time import market_source, MSK, instant

BASE = Path('/data/moex/transition')


def receipts(payload, response):
    expected = []
    for line in payload.splitlines():
        pointer, body = json.loads(line)
        day, digest, audit = verify(pointer, body.encode())
        expected.append((day, digest, audit['snapshot']))
    result = [json.loads(line) for line in response.splitlines()]
    if (len(expected) not in (1, 2) or (len(expected) == 2 and expected[0][0] >= expected[1][0])
            or [(r['session'], r['sha256'], r['snapshot']) for r in result] != expected
            or not all(r['shadow_only'] is True and r['projects'] == 6 for r in result)):
        raise ValueError('Unmatched shadow receipts')
    return result


def direct(name):
    payload = subprocess.check_output([sys.executable, str(BASE/'accept_shadow.py'), '--export', name])
    response = subprocess.check_output([
        'ssh', '-T', '-i', str(BASE/'delivery-key'), '-o', 'IdentitiesOnly=yes',
        '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'UserKnownHostsFile='+str(Path.home()/'moex-trial/ssh/known_hosts'),
        'soyo'], input=payload, timeout=150)
    return receipts(payload, response)


def calendar_state(today):
    expected = native_period(BASE.parent/'mxi-native', today)
    if expected is None:
        return {'calendar_pending': True}
    return {}


def inputs():
    from moexutils import lake
    version = read(ROOT/'latest.json')['version']
    folder(version)
    if (BASE.parent/'ops/refresh.pending').exists():
        raise ValueError('Incomplete market refresh')
    landing = BASE/'mxi-shadow'
    days = sorted(f.parent.name for f in landing.glob('????-??-??/receipt.json'))
    if not days:
        raise ValueError('No verified decision archive')
    now = dt.datetime.now(MSK)
    today = now.date()
    decision = dt.date.fromisoformat(days[-1])
    if decision > today:
        raise ValueError('Future decision')
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        sid = con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0]
    published = read(BASE.parent/'ops/published.json')
    period = market_source(read(BASE.parent/'ops/refresh.json'), published, sid, now)
    if period >= today:
        raise ValueError('Expected a completed trading day')
    if __package__:
        from .event_vector import release
    else:
        from event_vector import release
    vector = release(sid, period, now)
    fingerprint = {'vector_sha256': vector['details']['report_sha256']} if vector else {}
    return dict(**fingerprint, version=version, sessions=[str(today)], decision_day=str(decision), snapshot=sid,
                backup=published['snapshot'], **calendar_state(today))


def audit_delivery(job, *, persist=True):
    """Keep the consumer receipt and per-component diagnostics for each observed release."""
    meta = job['inputs']
    day, = meta['sessions']
    receipt, = job['receipts']
    if not re.fullmatch('sessions-[a-z0-9_]{8}', job['folder']):
        raise ValueError('Invalid release folder')
    root = BASE/job['folder']/dt.date.fromisoformat(day).isoformat()
    pointer = read(root/'latest.json')
    if not re.fullmatch(r'result-[0-9a-f]{64}\.json', pointer['result_ref']):
        raise ValueError('Invalid file reference')
    raw = (root/pointer['result_ref']).read_bytes()
    emitted, digest, audit = verify(pointer, raw)
    if (day != emitted or day != receipt['session'] or receipt['sha256'] != digest
            or receipt['snapshot'] != audit['snapshot'] or audit['snapshot'] != meta['snapshot']
            or receipt['projects'] != 6 or receipt['shadow_only'] is not True
            or not instant(pointer['generated_at']) <= instant(receipt['received_at']) <= dt.datetime.now(MSK)):
        raise ValueError('Inconsistent delivery proof')
    rows = {r['name']: r for r in json.loads(raw)['records']}
    lake = rows['moex-data']['details']['lake']
    period = rows['moex-data']['last_available_period']
    # A calendar that became available later cannot change a saved acceptance.
    expected = (None if meta.get('calendar_pending') else
                native_period(BASE.parent/'mxi-native', dt.date.fromisoformat(day)))
    summary = dict(session=day, receipt=receipt, snapshot=meta['snapshot'], backup=meta['backup'],
                   market_period=period, expected_period=str(expected) if expected else None,
                   market_aligned=expected is not None and period == str(expected)
                   and not meta.get('calendar_pending'),
                   qc=lake['latest_quality']['status'],
                   lagging=[d['table'] for d in lake['datasets'] if not d.get('last') or d['last'] < period],
                   components={k: dict(period=r['last_available_period'], state=r['state'],
                                       source=r['details']['availability']['source']) for k, r in rows.items()},
                   production_approved=False)
    if not persist:
        return summary
    dest = BASE/'delivery-audits'/day
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = dest/(digest+'.json')
    if not path.exists():
        save(path, summary)
    return summary


def main():
    if __package__:
        from . import receipt_recovery as recovery
    else:
        import receipt_recovery as recovery
    os.umask(0o077)
    (BASE/'direct.lock').open('a').close()
    with recovery.locked(BASE):
        pending = BASE/'pending-shadow.json'
        accepted = BASE/'delivered-shadow.json'
        if pending.exists():
            recovery.finish(BASE, automatic=True)
            print('Previous delivery verified; no publication')
            return
        current = inputs()
        if accepted.exists() and read(accepted)['inputs'] == current:
            audit_delivery(read(accepted))
            print('No changed inputs; no additional publication')
            return
        else:
            result = subprocess.check_output(
                [sys.executable, str(BASE/'session_shadow.py'), current['version'], current['decision_day']],
                cwd=BASE/'release', timeout=1000)
            summary = json.loads(result)
            if (summary['snapshot'] != current['snapshot'] or inputs() != current
                    or [summary['release_day']] != current['sessions']):
                raise RuntimeError('Source changed during preview')
            name = summary['folder']
            job = dict(inputs=current, folder=name)
            recovery.store(pending, job)
        _, _, pointer, _ = recovery.source(job)
        receipt, = direct(job['folder'])
        recovery.store(BASE/job['folder']/'response.json', dict(job=job, pointer=pointer, receipt=receipt))
        recovery.finish(BASE, automatic=True)
        print('SOYO verified', 1, 'reused', int(receipt['reused']))


if __name__ == '__main__':
    main()
