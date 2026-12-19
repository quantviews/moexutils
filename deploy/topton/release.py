"""Stage an immutable-by-convention MOEX source tree. No activation or service changes."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import zipfile


def allowed(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or str(p) != name or '\\' in name:
        return False
    if name in ('update_data.py', 'pyproject.toml'):
        return True
    extensions = {'deploy/topton': ('.py', '.sh', '.timer', '.service', '.lock'),
                  'moexutils': ('.py',), 'metadata': ('.csv', '.json', '.xlsx')}
    return p.suffix in extensions.get(str(p.parent), ())


def build(revision):
    def git(*args, **kwargs):
        return subprocess.check_output(['git', *args], **kwargs)

    if not re.fullmatch('[a-f0-9]{40}', revision):
        raise ValueError('Specify a full commit SHA')
    git('merge-base', '--is-ancestor', revision, 'origin/main')
    # git archive applies checkout filters (including CRLF on Windows).
    entries = git('ls-tree', '-r', '-z', revision, 'moexutils', 'deploy/topton',
                  'metadata', 'update_data.py', 'pyproject.toml')
    objects = {}
    for row in entries.decode().split('\0'):
        if not row:
            continue
        header, name = row.split('\t', 1)
        if allowed(name):
            mode, kind, oid = header.split()
            if mode not in ('100644', '100755') or kind != 'blob':
                raise ValueError('Not a regular source file: ' + name)
            objects[name] = oid
    batch = ''.join(oid + '\n' for oid in objects.values()).encode()
    stream = io.BytesIO(git('cat-file', '--batch', input=batch))
    files = {}
    for name, oid in objects.items():
        actual, kind, size = stream.readline().decode().split()
        payload = stream.read(int(size))
        if (actual != oid or kind != 'blob' or len(payload) != int(size)
                or stream.read(1) != b'\n'):
            raise ValueError('Invalid Git object: ' + name)
        files[name] = payload
    for required in ('moexutils/lake.py', 'deploy/topton/direct_shadow.py', 'update_data.py'):
        if required not in files:
            raise ValueError('Missing ' + required)
    return files


def manifest(revision, files):
    return dict(revision=revision, files={k: hashlib.sha256(v).hexdigest()
                                        for k, v in sorted(files.items())})


def install(base, revision, files):
    if not re.fullmatch('[a-f0-9]{40}', revision) or not files or not all(map(allowed, files)):
        raise ValueError('Invalid release')
    if base.resolve() != base:
        raise ValueError('Expected absolute physical release directory')
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = base / revision
    expected = manifest(revision, files)
    receipt = target / 'manifest.json'
    if target.is_symlink():
        raise ValueError('Unexpected release link')
    if not target.exists():
        import tempfile
        stage = Path(tempfile.mkdtemp(prefix='.staging-', dir=base))
        for name, payload in files.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        (stage / receipt.name).write_text(json.dumps(expected, indent=2), encoding='utf8')
        stage.rename(target)
    if target.resolve(strict=True) != target or receipt.is_symlink() or json.loads(receipt.read_bytes()) != expected:
        raise ValueError('Conflicting release manifest')
    for path in target.rglob('*'):
        if path.is_symlink() or (not path.is_dir() and path != receipt and
                                 path.relative_to(target).as_posix() not in files):
            raise ValueError('Unexpected release entry')
    for name, payload in files.items():
        if (target / name).read_bytes() != payload:
            raise ValueError('Release mismatch: ' + name)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision')
    parser.add_argument('--stage', action='store_true', help='Copy to an isolated TOPTON directory')
    args = parser.parse_args()
    files = build(args.revision)
    if args.stage:
        import inspect
        import shlex
        script = inspect.getsource(sys.modules[__name__]).split('def main():')[0] + """
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as archive:
    files = {name: archive.read(name) for name in archive.namelist()}
if hashlib.sha256(json.dumps(manifest(sys.argv[1], files), sort_keys=True).encode()).hexdigest() != sys.argv[2]:
    raise ValueError('Unexpected payload')
install(Path('/data/moex/releases/git'), sys.argv[1], files)
print(json.dumps(manifest(sys.argv[1], files)))
"""
        expected = manifest(args.revision, files)
        digest = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in files.items():
                archive.writestr(name, payload)
        result = subprocess.check_output(
            ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', 'topton',
             'umask 077; python3 -IB -c ' + shlex.quote(script) + ' ' + args.revision + ' ' + digest],
            input=data.getvalue(), timeout=180)
        if json.loads(result) != expected:
            raise ValueError('Remote verification failed')
    print(json.dumps(dict(revision=args.revision, files=len(files), staged=args.stage)))


if __name__ == '__main__':
    main()
