"""Owner-only transfer to TOPTON. No local staging, remote shell input or credentials."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path('/data/moex/private-inputs')
FILES = ('portfolio/workspace-config.json', 'portfolio/workspace/workspace.json',
         'portfolio/workspace/refresh-status.json', 'portfolio/research/telegram.json',
         'research/registry/control-center.json')


def validate(files):
    cfg, workspace, status, archive, registry = map(json.loads, files)
    if (set(cfg) != {'telegram'} or set(cfg['telegram']) != {'aliases'}
            or not workspace.get('id') or not workspace.get('market')
            or status.get('state') != 'complete' or not status.get('completed_at')
            or not archive.get('posts') or not archive.get('checked_at')
            or not registry.get('publications')):
        raise ValueError('Incomplete private inputs')


def collect(portfolio, research):
    cfg = json.loads((portfolio/'workspace-config.json').read_bytes())['telegram']
    source = (portfolio/cfg.get('archive', 'research/telegram.json')).resolve(strict=True)
    if not source.is_relative_to(portfolio.resolve()) or source.name != 'telegram.json':
        raise ValueError('Unexpected message archive')
    files = [json.dumps({'telegram': {'aliases': cfg.get('aliases')}}).encode(),
             (portfolio/'workspace/workspace.json').read_bytes(),
             (portfolio/'workspace/refresh-status.json').read_bytes(), source.read_bytes(),
             (research/'registry/control-center.json').read_bytes()]
    for raw in files:
        if not isinstance(json.loads(raw), dict):
            raise ValueError('Invalid private input')
    validate(files)
    return files


def receive(stream):
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, exist_ok=True)
    if ROOT.resolve() != ROOT or ROOT.stat().st_mode & 0o077 or ROOT.stat().st_uid != os.getuid():
        raise PermissionError('Private directory required')
    sizes = json.loads(stream.readline(1024))
    if len(sizes) != len(FILES) or not all(type(n) is int and 0 < n <= 200_000_000 for n in sizes):
        raise ValueError('Invalid lengths')
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        staging = Path(temp)/'inputs'
        hashes = {}
        for name, size in zip(FILES, sizes, strict=True):
            raw = stream.read(size)
            if len(raw) != size:
                raise EOFError('Short input')
            path = staging/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            hashes[name] = sha256(path.read_bytes()).hexdigest()
        manifest = json.dumps(hashes, sort_keys=True).encode()
        digest = sha256(manifest).hexdigest()
        if stream.read(65) != digest.encode():
            raise ValueError('Transfer checksum mismatch')
        validate([(staging/name).read_bytes() for name in FILES])
        (staging/'manifest.json').write_bytes(manifest)
        dest = ROOT/digest
        if not dest.exists():
            staging.rename(dest)
        if any(sha256((dest/k).read_bytes()).hexdigest() != v for k, v in hashes.items()):
            raise ValueError('Invalid private input version')
        if (dest/'manifest.json').read_bytes() != manifest:
            raise ValueError('Corrupt private manifest')
        candidate = Path(temp)/'incoming.json'
        candidate.write_text(json.dumps(dict(version=digest, received_at=datetime.now(timezone.utc).isoformat())))
        os.replace(candidate, ROOT/'incoming.json')
        print(digest)


def send(portfolio, research):
    files = collect(portfolio, research)
    if files != collect(portfolio, research):
        raise ValueError('Private inputs changed while reading')
    hashes = {k: sha256(v).hexdigest() for k, v in zip(FILES, files, strict=True)}
    digest = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    header = json.dumps(list(map(len, files))).encode() + b'\n'
    result = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                             'topton', 'python3 /data/moex/transition/private_inputs.py --receive'],
                            input=header+b''.join(files)+digest.encode(), capture_output=True, timeout=180, check=True)
    if result.stdout.strip() != digest.encode():
        raise ValueError('Receipt mismatch')
    print('Verified private inputs:', len(files), digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receive', action='store_true')
    parser.add_argument('--portfolio', type=Path)
    parser.add_argument('--research', type=Path)
    args = parser.parse_args()
    if args.receive:
        receive(sys.stdin.buffer)
    elif args.portfolio and args.research:
        send(args.portfolio, args.research)
    else:
        parser.error('Specify --portfolio and --research')
