"""Read-only evidence for a shadow night. Never trigger a run or approve production."""
import datetime as dt
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

MSK = ZoneInfo('Europe/Moscow')


def read(path):
    return json.loads(path.read_bytes())


def local(stamp):
    return dt.datetime.fromisoformat(stamp).astimezone(MSK)


def catchup(*, session, previous, previous_version, calendars, observed, refresh, published,
            restored, delivery, receiver):
    """Additional operator check, independent of scheduler and alert state.

    observed contains the distinct dates read from the isolated restored snapshot.
    calendars contains the independently confirmed dates after previous through the target.
    """
    tables = {'stocks_adjusted', 'indexes', 'bonds', 'futures'}
    if set(calendars) != tables or set(observed) != tables or any(not days for days in calendars.values()):
        raise ValueError('Missing session calendar or series')
    sid = refresh['snapshot']
    targets = {t: max(calendars[t]) for t in tables}
    if (len(set(targets.values())) != 1 or refresh['periods'] != targets
            or not all(previous < d < session for dates in calendars.values() for d in dates)):
        raise ValueError('Unconfirmed closing periods')
    missing = {t: sorted(set(calendars[t]) - set(observed[t])) for t in tables}
    proof = delivery['receipt']
    actual = restored['actual']
    if (sid <= previous_version or restored['returncode'] != 0
            or 'Verified ' + published['snapshot'] not in restored['log'].splitlines()
            or hashlib.sha256(actual).hexdigest() != refresh['fingerprint']
            or json.loads(actual)['version'] != sid or actual != restored['expected']
            or published['version'] != sid or published['fingerprint'] != refresh['fingerprint']
            or restored['snapshot'] != published['snapshot']
            or delivery['snapshot'] != sid or delivery['backup'] != published['snapshot']
            or delivery['session'] != session or delivery['market_period'] != targets['indexes']
            or delivery['market_aligned'] is not True or delivery['production_approved'] is not False
            or len(delivery['components']) != 6 or proof['projects'] != 6 or proof['shadow_only'] is not True
            or proof['session'] != session or proof['snapshot'] != sid
            or any(proof[k] != receiver[k] for k in ('session', 'snapshot', 'sha256', 'received_at',
                                                      'projects', 'shadow_only'))
            or local(refresh['verified_at']).date().isoformat() != session
            or not local(refresh['verified_at']) <= local(published['prepared_at'])
            <= local(published['verified_at']) <= local(proof['received_at'])):
        raise ValueError('Wrong restore or delivery evidence')
    return dict(missing=missing, complete=not any(missing.values()))


def accepted_digest(transition, day, sid, backup, receipts, aliases):
    """Pin one delivered edition. Never infer it from recency or market alignment."""
    try:
        job = read(transition/'delivered-shadow.json')
        meta = job['inputs']
        proof, = job['receipts']
        digest = proof['sha256']
        if (meta['sessions'] != [day] or meta['snapshot'] != sid or meta['backup'] != backup
                or not re.fullmatch('sessions-[a-z0-9_]{8}', job['folder'])
                or not re.fullmatch('[a-f0-9]{64}', digest) or aliases.count(digest) != 1
                or local(job['delivered_at']) < local(proof['received_at'])
                or not any(doc['receipt'] == proof for doc in receipts)):
            return None
        folder = transition/job['folder']/day
        pointer = read(folder/'latest.json')
        name = f'result-{digest}.json'
        if (folder.resolve() == folder and not (folder/'latest.json').is_symlink()
                and pointer['sha256'] == digest and pointer['result_ref'] == name
                and not (folder/name).is_symlink()
                and hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest):
            return digest
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None
    return None


def installation(base, receipt):
    manifest = read(receipt)
    files = manifest['files']
    event_files = manifest.get('event_files', {})
    roots = [(base, files), (Path.home()/'vectorbt-shadow/event-v1', event_files)]
    for root, mapping in roots:
        for name, digest in mapping.items():
            path = root/name
            if (Path(name).is_absolute() or '..' in Path(name).parts or not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
                return False
    return bool(files)


def recovery_log(run, latest):
    """Bind the final recheck to the original failed run, including its unchanged QC."""
    if run.name != 'recheck':
        raise ValueError('Missing final recheck')
    original = run.parent
    prior = read(original/'verified.json')
    proof = latest['recovery']
    if (proof['reason'] != 'bond_size' or proof['original_status'] != 'error'
            or proof != dict(prior['recovery'], previous_snapshot=prior['snapshot'])
            or not prior['snapshot'] < latest['snapshot']
            or prior['periods'] != latest['periods'] or prior['issues'] != latest['issues']
            or prior['status'] != latest['status'] or latest['status'] != 'issues'
            or not local(proof['checked_at']) <= local(prior['verified_at']) <= local(latest['verified_at'])):
        raise ValueError('Unrelated recovery')
    snapshots = []
    for path, ref in [(original, prior), (run, latest)]:
        raw = (path/'actual.json').read_bytes()
        doc = json.loads(raw)
        if (not (path/'completed').is_file() or hashlib.sha256(raw).hexdigest() != ref['fingerprint']
                or doc['version'] != ref['snapshot'] or len(doc['findings']) != ref['issues']):
            raise ValueError('Invalid recovery evidence')
        snapshots.append(doc)
    before, after = snapshots
    changed = {t for t in before['tables'].keys() | after['tables'].keys()
               if before['tables'].get(t) != after['tables'].get(t)}
    if (changed != {'update_runs', 'quality_log'} or before['findings'] != after['findings']
            or before['pins'] != after['pins'] or not set(before['snapshots']) < set(after['snapshots'])):
        raise ValueError('Market or history changed')
    raw = (original/'update.log').read_bytes()
    if hashlib.sha256(raw).hexdigest() != proof['log_sha256']:
        raise ValueError('Update log changed')
    if __package__:
        from .recheck_bond import failed_bond
    else:
        from recheck_bond import failed_bond
    log = raw.decode('utf8')
    if failed_bond(log) != proof['security']:
        raise ValueError('Wrong bond')
    return log


def registry_checks(log, recovered):
    counts = re.findall(r'Bond sizes: [0-9]+ confirmed, ([0-9]+) unresolved', log)
    return options_complete(log) and counts == (['1'] if recovered else ['0'])


def options_complete(log):
    options = re.findall(r'Options registry: (.*)', log)
    if not options:
        return False
    saved = re.fullmatch(r'saved (\d+)/(\d+) series, \d+ contract rows', options[-1])
    if saved:
        return saved[1] == saved[2]
    return bool(re.fullmatch(r'0 pending / \d+ relevant series', options[-1]))


def restricted_sizes(log, latest, period):
    # Disclose the one explicitly blocked dependency. Never waive a size disagreement.
    ref = latest.get('reference') or {}
    return (latest.get('status') == 'issues' and latest.get('issues', 0) > 0
            and not latest.get('recovery') and ref.get('status') == 'stale'
            and ref.get('required') == period and bool(ref.get('through'))
            and dt.date.fromisoformat(ref['through']) < dt.date.fromisoformat(period)
            and 'bond_size_refresh' in ref.get('blocked', [])
            and 'Bond size' not in log and '[ERROR]' not in log
            and log.count('[WARN]') == 1
            and re.search(r'\[WARN\] [^\n]*Reference Data \d{4}-\d{2}-\d{2} offset=\d+ '
                          r'HTTP (?:200: subscription required|40[13]: access denied)', log) is not None
            and '[SOURCE] Reference Data restricted; dated parameters and bond size refresh blocked' in log
            and '[refdata_stale] stock_refdata:' in log
            and options_complete(log))


def check(base, day, period, receipt):
    ops = base/'ops'
    transition = base/'transition'
    latest = read(ops/'refresh.json')
    published = read(ops/'published.json')
    sid = latest['snapshot']
    recovery = bool(latest.get('recovery'))
    pattern = 'refresh.*/recheck/verified.json' if recovery else 'refresh.*/verified.json'
    logs = [p.parent for p in ops.glob(pattern) if read(p) == latest]
    log = ''
    if len(logs) == 1 and (logs[0]/'completed').is_file():
        try:
            log = recovery_log(logs[0], latest) if recovery else (logs[0]/'update.log').read_text()
        except (ValueError, KeyError, TypeError, OSError, ImportError):
            log = ''
    receipts, aliases = [], []
    for path in sorted((transition/'delivery-audits'/day).glob('*.json')):
        doc = read(path)
        r = doc['receipt']
        aliases.append(r['sha256'])
        if (doc['snapshot'] == sid and doc['backup'] == published['snapshot']
                and doc['session'] == r['session'] == day and r['snapshot'] == sid
                and r['shadow_only'] is True and r['projects'] == len(doc['components']) == 6
                and r['sha256'] == path.stem and doc['production_approved'] is False
                and local(r['received_at']) >= local(published['verified_at'])):
            receipts.append(doc)
    digest = accepted_digest(transition, day, sid, published['snapshot'], receipts, aliases)
    start = dt.datetime.fromisoformat(day).replace(hour=4, tzinfo=MSK)
    journal = subprocess.check_output([
        'journalctl', '--user', '-u', 'moex-market-backup.service', '--no-pager',
        '--since', '@'+str(int(start.timestamp())), '--until', '@'+str(int(start.timestamp())+14400),
        '-o', 'json'], text=True)
    messages = [json.loads(row)['MESSAGE'] for row in journal.splitlines()]
    current = local(latest['verified_at']).date() == start.date()
    gates = dict(
        service=sum(m.startswith('Finished ') for m in messages) == 1
                and not any('Failed' in m for m in messages),
        installed=installation(base, receipt),
        refreshed=current and bool(log),
        on_time=start <= local(latest['verified_at']) < start + dt.timedelta(hours=4),
        periods=current and len(latest['periods']) == 4 and set(latest['periods'].values()) == {period},
        registries=current and registry_checks(log, recovery),
        backup=current and local(published['verified_at']).date() == start.date()
               and published['version'] == sid and published['fingerprint'] == latest['fingerprint']
               and local(published['verified_at']) >= local(latest['verified_at'])
               and any(json.loads(line).get('snapshot_id') == published['snapshot']
                       for line in (ops/'backup.ndjson').read_text().splitlines()),
        clear=not (ops/'refresh.pending').exists() and not (transition/'pending-shadow.json').exists(),
        delivery=current and any(doc['receipt']['sha256'] == digest and doc['market_aligned'] is True
                     and doc['market_period'] == period for doc in receipts),
        quality=current and latest['status'] == 'ok' and latest['issues'] == 0,
    )
    delivered = current and any(doc['receipt']['sha256'] == digest
                                and doc['market_period'] == period for doc in receipts)
    restricted = current and restricted_sizes(log, latest, period)
    technical = (all(ok for name, ok in gates.items() if name not in ('quality', 'registries', 'delivery'))
                 and (gates['registries'] or restricted) and delivered)
    return dict(day=day, snapshot=sid, backup=published['snapshot'], issues=latest['issues'],
                technical_ok=technical, receipt_verified=delivered,
                calendar_aligned=gates['delivery'], blocked_registries=['bond_sizes'] if restricted else [],
                quality_status=latest['status'] if current else 'no_current_release',
                snapshot_day=local(latest['verified_at']).date().isoformat(),
                recovery_verified=recovery and gates['refreshed'] and gates['registries'],
                gates=gates, accepted=all(gates.values()), receipts=[r['receipt']['sha256'] for r in receipts],
                delivery_sha256=digest, production_approved=False)


if __name__ == '__main__':
    base = Path('/data/moex')
    manifest = Path(sys.argv[3]) if len(sys.argv) > 3 else base/'ops/nightly-installation.json'
    result = check(base, sys.argv[1], sys.argv[2], manifest)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['accepted'] else 1)
