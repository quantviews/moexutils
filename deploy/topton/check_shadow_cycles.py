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


def check(base, day, period, receipt):
    ops = base/'ops'
    transition = base/'transition'
    latest = read(ops/'refresh.json')
    published = read(ops/'published.json')
    sid = latest['snapshot']
    logs = [p.parent for p in ops.glob('refresh.*/verified.json') if read(p) == latest]
    log = (logs[0]/'update.log').read_text(errors='replace') if len(logs) == 1 else ''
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
    gates = dict(
        service=sum(m.startswith('Finished ') for m in messages) == 1
                and not any('Failed' in m for m in messages),
        installed=all(hashlib.sha256((base/k).read_bytes()).hexdigest() == v
                      for k, v in read(receipt)['files'].items()),
        refreshed=len(logs) == 1 and (logs[0]/'completed').exists()
                  and start <= local(latest['verified_at']) < start + dt.timedelta(hours=4),
        periods=len(latest['periods']) == 4 and set(latest['periods'].values()) == {period},
        registries='Bond sizes:' in log and 'Options registry:' in log and '0 unresolved' in log,
        backup=published['version'] == sid and published['fingerprint'] == latest['fingerprint']
               and local(published['verified_at']) >= local(latest['verified_at'])
               and any(json.loads(line).get('snapshot_id') == published['snapshot']
                       for line in (ops/'backup.ndjson').read_text().splitlines()),
        clear=not (ops/'refresh.pending').exists() and not (transition/'pending-shadow.json').exists(),
        delivery=any(doc['receipt']['sha256'] == digest and doc['market_aligned'] is True
                     and doc['market_period'] == period for doc in receipts),
        quality=latest['status'] == 'ok' and latest['issues'] == 0,
    )
    return dict(day=day, snapshot=sid, backup=published['snapshot'], issues=latest['issues'],
                gates=gates, accepted=all(gates.values()), receipts=[r['receipt']['sha256'] for r in receipts],
                delivery_sha256=digest, production_approved=False)


if __name__ == '__main__':
    result = check(Path('/data/moex'), sys.argv[1], sys.argv[2], Path(sys.argv[3]))
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['accepted'] else 1)
