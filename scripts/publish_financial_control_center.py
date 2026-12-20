"""Collect operational metadata and deliver it to the existing owner-only portal."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid


REMOTE = '''import hashlib,json,os,pathlib,sys
import fcntl
from datetime import datetime
base=pathlib.Path.home()/'control-center'
stage=base/'incoming'/sys.argv[1]
sys.path.insert(0,str(base/'current'))
from financial import load
from refresh import trusted_projects
rows,observed=load(stage,*trusted_projects(base))
lock=(base/'install.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
dest=base/'feeds/financial-analytics'
dest.mkdir(parents=True,exist_ok=True,mode=0o700)
pointer=json.loads((stage/'latest.json').read_text())
if (dest/'latest.json').exists():
    old=json.loads((dest/'latest.json').read_text())
    if datetime.fromisoformat(old['generated_at'])>datetime.fromisoformat(observed):
        raise ValueError('Refuse older financial release')
name=pointer['result_ref']
target=dest/name
if target.exists():
    if hashlib.sha256(target.read_bytes()).hexdigest()!=pointer['sha256']:
        raise ValueError('Existing release corrupted')
    (stage/name).unlink()
else:
    os.chmod(stage/name,0o600)
    os.replace(stage/name,target)
os.chmod(stage/'latest.json',0o600)
os.replace(stage/'latest.json',dest/'latest.json')
stage.rmdir()
print(json.dumps({'status':'delivered','sha256':pointer['sha256'],'generated_at':observed,'projects':len(rows)}))
'''


def checked(args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=90, **kwargs).stdout


def release(folder):
    pointer_bytes = (folder/'latest.json').read_bytes()
    pointer = json.loads(pointer_bytes)
    ref = pointer.get('result_ref', '')
    if not re.fullmatch(r'result-[a-f0-9]{64}\.json', ref):
        raise ValueError('Unsafe release reference')
    path = (folder/ref).resolve()
    if path.parent != folder.resolve():
        raise ValueError('Release outside export root')
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if pointer.get('sha256') != digest or ref != f'result-{digest}.json':
        raise ValueError('Release checksum mismatch')
    return pointer_bytes, ref, payload


def inventory_at_main(folder):
    """Both files must come from one immutable commit, never a developer checkout."""
    def raw(endpoint):
        return subprocess.run(
            ['gh', 'api', '--hostname', 'github.com', '-H', 'Accept: application/vnd.github.raw+json',
             'repos/quantviews/infrastructure/' + endpoint],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30
        ).stdout

    commit = json.loads(raw('git/ref/heads/main'))['object']['sha']
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('Invalid Infrastructure revision')
    for name in ('projects.yaml', 'datasets.yaml'):
        payload = raw(f'contents/inventory/{name}?ref={commit}')
        records = json.loads(payload)
        if not isinstance(records, list) or not records:
            raise ValueError('Invalid Infrastructure inventory')
        (folder/name).write_bytes(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='soyo')
    parser.add_argument('--output', type=Path, default=Path(os.environ.get('MOEX_DATA_ROOT', 'F:/moex-data'))/'reports/control-center/financial-analytics')
    parser.add_argument('--existing', action='store_true', help='Deliver last export without recollection')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', args.host):
        raise ValueError('Invalid SSH host')
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    # Windows Task Scheduler uses IgnoreNew; the lock also protects manual starts.
    with (args.output/'delivery.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.existing:
            with tempfile.TemporaryDirectory() as work:
                inventory_at_main(Path(work))
                checked([sys.executable, '-m', 'moexutils.control_center', '--inventory-root', work,
                         '--output', str(args.output)], cwd=root)
        pointer, ref, payload = release(args.output)
        token = 'financial-' + uuid.uuid4().hex
        ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10', args.host]
        checked(ssh + [f'umask 077; mkdir -p ~/control-center/incoming/{token}'])
        with tempfile.TemporaryDirectory() as work:
            stage = Path(work)
            (stage/'latest.json').write_bytes(pointer)
            (stage/ref).write_bytes(payload)
            checked(['scp', '-q', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10',
                     str(stage/ref), str(stage/'latest.json'),
                     f'{args.host}:control-center/incoming/{token}/'])
        receipt = json.loads(checked(ssh + [f'python3 - {token}'], input=REMOTE))
        receipt['delivered_at'] = datetime.now(timezone.utc).isoformat()
        # A delivery receipt is not a consumer acceptance receipt.
        target = args.output/'delivery-receipt.json'
        temp = target.with_suffix('.tmp')
        temp.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        os.replace(temp, target)
        print(json.dumps(receipt))


if __name__ == '__main__':
    main()
