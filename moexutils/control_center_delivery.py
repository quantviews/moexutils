"""Collect and publish the owner-only financial feed; never run financial calculations."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import uuid


def run(argv, timeout=120):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{Path(argv[0]).name} failed ({result.returncode})')
    return result.stdout


def atomic(path, value):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        temporary = Path(f.name)
    os.replace(temporary, path)


REMOTE = '''import hashlib,json,os,pathlib,subprocess,sys
base=pathlib.Path.home()/'control-center'
stage=base/'incoming'/sys.argv[1]
sys.path.insert(0,str(base/'current'))
from financial import load
inventory=json.loads((base/'current/web/snapshot.json').read_bytes())['sources']['projects']['rows']
rows,observed=load(stage,inventory)
pointer=json.loads((stage/'latest.json').read_bytes())
ref=pointer['result_ref']
target=base/'feeds/financial-analytics'
target.mkdir(parents=True,exist_ok=True,mode=0o700)
destination=target/ref
if destination.exists():
    if hashlib.sha256(destination.read_bytes()).hexdigest()!=pointer['sha256']:
        raise ValueError('Existing release corrupted')
else:
    with destination.open('xb') as f: f.write((stage/ref).read_bytes())
    destination.chmod(0o600)
os.replace(stage/'latest.json',target/'latest.json')
(target/'latest.json').chmod(0o600)
subprocess.run([sys.executable,str(base/'current/refresh.py'),'--only','financial_analytics'],check=True)
state=json.loads((base/'state/snapshot.json').read_bytes())['sources']['financial_analytics']
if state['state']!='connected' or len(state['rows'])!=6 or any(r.get('version')!=pointer['sha256'] for r in state['rows']):
    raise ValueError('Consumer did not accept the delivered version')
print(json.dumps({'state':state['state'],'projects':len(rows),'sha256':pointer['sha256'],'observed':observed}))
(stage/ref).unlink()
stage.rmdir()
'''


def deliver(folder, host):
    # Freeze the pointer before transfer; another manual collector cannot mix versions.
    pointer = json.loads((folder/'latest.json').read_bytes())
    digest = pointer['sha256']
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid release digest')
    name = f'result-{digest}.json'
    if pointer['result_ref'] != name or hashlib.sha256((folder/name).read_bytes()).hexdigest() != digest:
        raise ValueError('Invalid release checksum')
    stage = 'financial-' + uuid.uuid4().hex
    options = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']
    with tempfile.TemporaryDirectory() as temporary:
        local_pointer = Path(temporary)/'latest.json'
        local_pointer.write_text(json.dumps(pointer), encoding='utf-8')
        run(['ssh', '-n', '-T', *options, host,
             f'umask 077; mkdir -p ~/control-center/incoming/{stage}'])
        run(['scp', '-q', *options, str(folder/name), str(local_pointer),
             f'{host}:control-center/incoming/{stage}/'])
        receipt = run(['ssh', '-n', '-T', *options, host,
                       'python3 -c ' + shlex.quote(REMOTE) + ' ' + stage])
    return json.loads(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('F:/moex-data/reports/control-center/financial-analytics'))
    parser.add_argument('--host', default='soyo')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output/'delivery-status.json'
    status = {'started_at': datetime.now(timezone.utc).isoformat(), 'state': 'running'}
    atomic(status_path, status)
    try:
        run([sys.executable, '-m', 'moexutils.control_center', '--output', str(args.output)], timeout=600)
        status['receipt'] = deliver(args.output, args.host)
        status['state'] = 'success'
    except Exception as exc:
        status.update(state='failed', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        status['finished_at'] = datetime.now(timezone.utc).isoformat()
        atomic(status_path, status)
        archive = args.output/'deliveries'
        archive.mkdir(exist_ok=True)
        atomic(archive/(status['started_at'].replace(':', '-') + '.json'), status)


if __name__ == '__main__':
    main()
