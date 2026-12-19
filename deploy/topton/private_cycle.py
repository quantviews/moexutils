"""TOPTON only. Promote complete releases after an encrypted, verified NAS restore."""
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from .private_inputs import FILES, ROOT, validate
    from .session_shadow import validate_private
else:
    from private_inputs import FILES, ROOT, validate
    from session_shadow import validate_private

OPS = Path('/data/moex/ops')
REPO = 'rclone:nas:data/backup/moex-data/private-v1'


def read(path):
    return json.loads(path.read_bytes())


def save(path, doc):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as f:
        json.dump(doc, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def folder(version):
    if not re.fullmatch('[a-f0-9]{64}', version):
        raise ValueError('Bad release identifier')
    path = ROOT/version
    validate_private(path)
    found = {str(f.relative_to(path)) for f in path.rglob('*') if not f.is_dir()}
    if found != {*FILES, 'manifest.json'} or any(f.is_symlink() for f in path.rglob('*')):
        raise ValueError('Unexpected private content')
    validate([(path/f).read_bytes() for f in FILES])
    return path


def monotonic(old, candidate):
    for name, field in [(FILES[2], 'completed_at'), (FILES[3], 'checked_at')]:
        if dt.datetime.fromisoformat(read(candidate/name)[field]) < dt.datetime.fromisoformat(read(old/name)[field]):
            raise ValueError('Older input refused')


def restic(*args):
    env = dict(os.environ, RCLONE_CONFIG=str(OPS/'nas.conf'), RESTIC_PASSWORD_FILE=str(OPS/'restic.key'),
               RESTIC_CACHE_DIR=str(ROOT/'cache'), PATH=str(OPS/'tools/usr/bin')+':/usr/bin:/bin')
    return subprocess.check_output([str(OPS/'tools/usr/bin/restic'), '-r', REPO, *args],
                                   env=env, timeout=1200, stderr=subprocess.PIPE)


def backup(path):
    matches = json.loads(restic('snapshots', '--json', '--tag', path.name)) or []
    if matches:
        sid = matches[-1]['id']
    else:
        response = restic('backup', '--json', '--tag', path.name, str(path))
        sid = json.loads(response.splitlines()[-1])['snapshot_id']
    if not re.fullmatch('[0-9a-f]{8,64}', sid):
        raise ValueError('Invalid snapshot ID')
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        restic('restore', sid, '--target', temp, '--verify')
        restored = Path(temp)/path.relative_to('/')
        validate_private(restored)
        if read(restored/'manifest.json') != read(path/'manifest.json'):
            raise ValueError('NAS recovery mismatch')
    return sid


def main():
    import fcntl
    os.umask(0o077)
    with (ROOT/'private.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = ROOT/'latest.json'
        old = read(current) if current.exists() else None
        pointer = read(ROOT/'incoming.json')
        path = folder(pointer['version'])
        now = dt.datetime.now(dt.timezone.utc)
        if old:
            monotonic(folder(old['version']), path)
        if (old and old['version'] == path.name and
                now - dt.datetime.fromisoformat(old['verified_at']) < dt.timedelta(hours=24)):
            print('Unchanged, previous restore verified within 24 hours')
            return
        sid = backup(path)
        folder(path.name)
        if read(ROOT/'incoming.json')['version'] != path.name:
            raise RuntimeError('New delivery during restore')
        save(current, dict(pointer, snapshot=sid, verified_at=dt.datetime.now(dt.timezone.utc).isoformat()))
        print('NAS restore verified and active version selected:', sid)


if __name__ == '__main__':
    main()
