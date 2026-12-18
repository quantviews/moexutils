"""Prepare a private supplemental backup in a NEW directory during a writer freeze."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess


def inventory(root):
    files = {}

    def visit(folder):
        for p in folder.iterdir():
            mode = p.lstat().st_mode
            if (p.name.lower().endswith(('.pem', '.key', '.pgpass'))
                    or p.name.lower().startswith(('.env', 'pgpass'))):
                raise ValueError('Sensitive path requires review')
            if stat.S_ISDIR(mode):
                visit(p)
            elif stat.S_ISREG(mode):
                with p.open('rb') as f:
                    files[p.relative_to(root).as_posix()] = hashlib.file_digest(f, 'sha256').hexdigest()
            else:
                raise ValueError('Links and special files are forbidden')

    visit(root)
    if not any(k.startswith('lake/') and k.endswith('.parquet') for k in files):
        raise ValueError('Missing lake data')
    return files


def pg(*args):
    return subprocess.check_output(args, text=True).strip()


def version(db, logical):
    sql = ("SELECT value, (SELECT max(snapshot_id) FROM ducklake_snapshot) "
           "FROM ducklake_metadata WHERE key='data_path'")
    row = pg('psql', '-XwAt', '-v', 'ON_ERROR_STOP=1', '-d', db, '-c', sql)
    location, sid = row.split('|')
    if location != str(logical / 'lake') + '/' or not sid.isdecimal():
        raise ValueError('Unexpected catalog location or snapshot')
    return int(sid)


def stage(plan, target):
    # The plan is private. Never follow arbitrary links or infer coverage from a parent.
    base = Path(plan['physical_base'])
    logical = Path(plan['logical_base'])
    mapping = plan['catalogs']
    if (len(mapping) != 5 or len(set(mapping.values())) != 3
            or any(not re.fullmatch('[a-z][a-z0-9_]*', name)
                           for name in [*mapping, *mapping.values()])):
        raise ValueError('Invalid catalog mapping')
    for p in (logical, base, target.parent):
        if not p.is_absolute() or p.resolve(strict=True) != p:
            raise ValueError('Expected canonical absolute paths')
    if target.is_relative_to(base) or target.is_relative_to(logical):
        raise ValueError('Destination overlaps source')
    target.mkdir(mode=0o700)
    roots = {}
    for name in sorted(set(mapping.values())):
        src = base / name / 'data'
        link = logical / name / 'data'
        if (src.resolve(strict=True) != src or link.parent.resolve() != link.parent
                or not link.is_symlink() or link.resolve(strict=True) != src):
            raise ValueError('Wrong trial target')
        roots[name] = src

    def versions():
        return {db: version(db, logical / name / 'data') for db, name in mapping.items()}

    start = versions()
    original = {name: inventory(src) for name, src in roots.items()}
    dumps = {}
    for db in mapping:
        dump = target / (db + '.dump')
        pg('pg_dump', '-w', '-Fc', '-f', str(dump), '-d', db)
        if ' TABLE DATA ' not in pg('pg_restore', '-l', str(dump)):
            raise ValueError('Empty catalog')
        with dump.open('rb') as f:
            dumps[db] = hashlib.file_digest(f, 'sha256').hexdigest()
    for name, src in roots.items():
        dest = target / name / 'data'
        shutil.copytree(src, dest, symlinks=True)
        if inventory(dest) != original[name]:
            raise ValueError('Incomplete copy')
    for name, src in roots.items():
        if inventory(src) != original[name]:
            raise ValueError('Source changed')
    if versions() != start:
        raise ValueError('Catalog changed')
    doc = dict(schema=1, catalogs=mapping, versions=start, dumps=dumps, files=original)
    # A partial directory never has the completion marker.
    tmp = target / 'manifest.partial'
    tmp.write_text(json.dumps(doc, sort_keys=True), encoding='utf8')
    tmp.rename(target / 'manifest.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if os.name != 'posix':
        parser.error('Requires POSIX permissions and Unix sockets')
    if not os.environ.get('PGHOST', '').startswith('/') or os.environ.get('PGHOSTADDR'):
        parser.error('Use a dedicated local PostgreSQL socket')
    stage(json.loads(args.plan.read_bytes()), args.target)
