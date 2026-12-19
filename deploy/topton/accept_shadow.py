"""Manual relay of owner summaries only. SOYO runs the installed adapter in a private base."""
import argparse
import datetime as dt
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def verify(pointer, raw):
    digest = sha256(raw).hexdigest()
    doc = json.loads(raw)
    if (pointer['sha256'] != digest or pointer['result_ref'] != f'result-{digest}.json'
            or pointer['source_id'] != doc['source_id'] or doc['source_id'] != 'financial_analytics'
            or doc['audience'] != 'owner' or pointer['audience'] != 'owner'
            or pointer['generated_at'] != doc['generated_at']):
        raise ValueError('Unexpected feed')
    records = doc['records']
    if (len(records) != 6 or len({r['project_id'] for r in records}) != 6
            or not all(r['details'].get('shadow_only') is True for r in records)):
        raise ValueError('Not a six-project shadow feed')
    audit = next(r for r in records if r['name'] == 'futures-analytics')['details']['archived_session_audit']
    if any('availability' in r['details'] for r in records):
        if __package__:
            from .shadow_time import check
        else:
            from shadow_time import check
        day, sid = check(doc)
        return day, digest, dict(audit, snapshot=sid, current_diagnostic=True)
    day = dt.date.fromisoformat(audit['session']).isoformat()
    if audit['orders_sent'] is not False or day != audit['session']:
        raise ValueError('Invalid session')
    return day, digest, audit


def export(folder):
    if not re.fullmatch(r'sessions-[a-z0-9_]{8}', folder):
        raise ValueError('Unexpected shadow folder')
    root = Path('/data/moex/transition')/folder
    days = sorted(root.glob('????-??-??'))
    if len(days) not in (1, 2):
        raise ValueError('Unexpected delivery count')
    for day in days:
        pointer = json.loads((day/'latest.json').read_bytes())
        if not re.fullmatch(r'result-[a-f0-9]{64}\.json', pointer['result_ref']):
            raise ValueError('Bad result ref')
        raw = (day/pointer['result_ref']).read_bytes()
        if verify(pointer, raw)[0] != day.name:
            raise ValueError('Wrong day')
        print(json.dumps([pointer, raw.decode()]))


def adapter_release(release, tmp, inventory, version):
    """Use an independently provisioned inventory only for a disconnected seed."""
    seed = json.loads((release/'web/snapshot.json').read_bytes())
    projects = seed['sources']['projects']
    if projects['rows'] or projects['state'] != 'disconnected':
        return release
    raw = inventory.read_bytes()
    if sha256(raw).hexdigest() != version:
        raise ValueError('Unverified Infrastructure inventory version')
    rows = json.loads(raw)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Invalid Infrastructure inventory')
    projects['rows'] = rows
    isolated = tmp/'adapter'
    (isolated/'web').mkdir(parents=True)
    if (release/'deploy').is_dir():
        shutil.copytree(release/'deploy', isolated/'deploy', ignore=shutil.ignore_patterns('__pycache__'))
    for pattern in ('*.py', '*.json'):
        for path in release.glob(pattern):
            shutil.copyfile(path, isolated/path.name)
    (isolated/'web/snapshot.json').write_text(json.dumps(seed))
    return isolated


def accept(stream):
    import fcntl
    os.umask(0o077)
    root = Path.home()/'control-center-shadow/financial'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.resolve() != root or root.stat().st_mode & 0o077:
        raise PermissionError('Unsafe shadow directory')
    release = (Path.home()/'control-center/current').resolve(strict=True)
    pending = []
    for line in stream:
        pointer, body = json.loads(line)
        raw = body.encode()
        day, digest, audit = verify(pointer, raw)
        pending.append((day, digest, audit, pointer, raw))
    current = [p for p in pending if p[2].get('current_diagnostic')]
    if current:
        if len(pending) != 1:
            raise ValueError('Expected one current release')
    elif (len(pending) != 2 or pending[0][0] >= pending[1][0]
          or pending[0][2]['decision'] == pending[1][2]['decision']):
        raise ValueError('Duplicate or unordered sessions')
    with (root/'accept.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for day, digest, audit, pointer, raw in pending:
            dest = root/day/digest
            reused = dest.exists()
            if not reused:
                dest.parent.mkdir(exist_ok=True)
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    base = Path(tmp)/'isolated'
                    feed = base/'feeds/financial-analytics'
                    feed.mkdir(parents=True)
                    (feed/pointer['result_ref']).write_bytes(raw)
                    (feed/'latest.json').write_text(json.dumps(pointer))
                    version = json.loads(raw)['infrastructure_version']
                    adapter = adapter_release(release, Path(tmp), root.parent/'projects.json', version)
                    subprocess.run([sys.executable, str(adapter/'refresh.py'), '--base', str(base),
                                    '--only', 'financial_analytics'], check=True, timeout=90)
                    check_snapshot(base, digest)
                    receipt = dict(session=day, sha256=digest, projects=6, snapshot=audit['snapshot'],
                                   received_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                                   adapter_sha256=sha256((adapter/'financial.py').read_bytes()).hexdigest(),
                                   inventory_sha256=version if adapter != release else None,
                                   shadow_only=True)
                    (base/'receipt.json').write_text(json.dumps(receipt))
                    base.rename(dest)
            check_snapshot(dest, digest)
            receipt = json.loads((dest/'receipt.json').read_bytes())
            if receipt['sha256'] != digest or receipt['session'] != day:
                raise ValueError('Receipt mismatch')
            print(json.dumps(dict(receipt, reused=reused)))


def check_snapshot(base, digest):
    src = json.loads((base/'state/snapshot.json').read_bytes())['sources']['financial_analytics']
    rows = src['rows']
    if (src['state'] != 'connected' or len(rows) != 6 or len({r['id'] for r in rows}) != 6
            or any(r['version'] != digest for r in rows)):
        raise ValueError('Control Center did not accept the shadow release')
    path = base/'feeds/financial-analytics'/f'result-{digest}.json'
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Shadow artifact changed')


def relay(folder):
    if not re.fullmatch(r'sessions-[a-z0-9_]{8}', folder):
        raise ValueError('Unexpected folder')
    ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes']
    feed = subprocess.check_output(ssh+['topton', 'python3 /data/moex/transition/accept_shadow.py --export '+folder],
                                   timeout=60)
    subprocess.run(ssh+['soyo', 'python3 ~/control-center-shadow/accept_shadow.py --accept'],
                   input=feed, check=True, timeout=210)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--export')
    mode.add_argument('--accept', action='store_true')
    mode.add_argument('--relay')
    a = p.parse_args()
    if a.export:
        export(a.export)
    elif a.accept:
        accept(sys.stdin)
    else:
        relay(a.relay)
