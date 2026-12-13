"""Pull a verified, offline DuckLake reader from TOPTON over SSH."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import duckdb


def validate(doc, *, market=False):
    source = 'moex_market' if market else 'moex_run36163'
    if (doc['schema'] != 2 or not doc['tables'] or doc['database'] != source or doc['duckdb'] != duckdb.__version__
            or type(doc['version']) is not int or doc['version'] < 1 or not doc['files']):
        raise ValueError('Unexpected source or DuckDB version')
    names = set()
    for name, size, digest in doc['files']:
        if (not re.fullmatch(r'main/[a-zA-Z0-9._=+/-]+\.parquet', name) or name.lower() in names
                or any(not part or part.endswith('.') or Path(part).is_reserved() for part in name.split('/'))
                or type(size) is not int or size <= 0 or not re.fullmatch('[a-f0-9]{64}', digest)):
            raise ValueError('Invalid or duplicate file entry')
        names.add(name.lower())
    if not 0 < doc['catalog_size'] < 1024**3 or not re.fullmatch('[a-f0-9]{64}', doc['catalog_sha256']):
        raise ValueError('Invalid catalog')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def receive(stream, path, size, digest):
    hasher = hashlib.sha256()
    with path.open('xb') as f:
        while size:
            block = stream.read(min(size, 1024**2))
            if not block:
                raise EOFError('Short SSH response')
            f.write(block)
            hasher.update(block)
            size -= len(block)
    if hasher.hexdigest() != digest:
        raise ValueError('Checksum mismatch')


def check(catalog, version, expected):
    with duckdb.connect() as db:
        db.execute("LOAD ducklake")
        db.execute("ATTACH 'ducklake:" + catalog.as_posix().replace("'", "''") + "' AS lake (READ_ONLY)")
        actual, count = db.execute("SELECT max(snapshot_id),count(*) FROM ducklake_snapshots('lake')").fetchone()
        if actual != version or not db.execute("SELECT count(*) FROM lake.bonds").fetchone()[0]:
            raise ValueError('Unexpected snapshot or missing bonds')
        names = db.execute("""SELECT table_name FROM information_schema.tables
            WHERE table_catalog='lake' AND table_type='BASE TABLE'""").fetchall()
        if {name for name, in names} != set(expected):
            raise ValueError('Unexpected table inventory')
        for name, in names:
            table = '"' + name.replace('"', '""') + '"'
            row = db.execute(f"""SELECT count(*),sum(hash(x)::HUGEINT),bit_xor(hash(x))
                FROM (SELECT * FROM lake.{table} AT (VERSION => {int(version)})) x""").fetchone()
            if list(row) != expected[name]:
                raise ValueError('Table differs from TOPTON: ' + name)
        return count


def current(folder):
    pointer = json.loads((folder/'current.json').read_bytes())
    version = pointer['version']
    digest = pointer['sha256']
    if type(version) is not int or not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('Invalid pointer')
    catalog = folder/f'{version}-{digest}.ducklake'
    if sha(catalog) != digest:
        raise ValueError('Reader catalog checksum mismatch')
    return catalog, pointer


def publish(folder, proc, *, market=False):
    doc = json.loads(proc.stdout.readline(32*1024**2))
    validate(doc, market=market)
    version = doc['version']
    old = current(folder)[1] if (folder/'current.json').exists() else None
    if old and old.get('source', 'moex_run36163') != doc['database']:
        raise ValueError('Different source catalog. Use a separate directory')
    if old and old['version'] > version:
        raise ValueError('Older snapshot refused')
    base = folder/'lake'
    index = folder/'parquet.json'
    known = json.loads(index.read_bytes()) if index.exists() else {}
    missing = []
    for i, (name, size, digest) in enumerate(doc['files']):
        path = base/name
        if path.resolve() != path:
            raise ValueError('Unexpected link in cache')
        if known.get(name.lower(), digest) != digest:
            raise ValueError('Immutable file changed. Use a separate directory')
        known[name.lower()] = digest
        if not path.exists() or path.stat().st_size != size or sha(path) != digest:
            missing.append(i)
    manifest = hashlib.sha256(json.dumps(doc['files']).encode()).hexdigest()
    if old and old['version'] == version and old['manifest'] != manifest:
        raise ValueError('Conflicting snapshot. Use a separate directory')
    logical = hashlib.sha256(json.dumps(doc['tables'], sort_keys=True).encode()).hexdigest()
    reuse = old and old['version'] == version and old.get('logical') == logical and not missing
    proc.stdin.write(json.dumps(None if reuse else missing).encode()+b'\n')
    proc.stdin.close()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        if not reuse:
            catalog = stage/'copy.ducklake'
            receive(proc.stdout, catalog, doc['catalog_size'], doc['catalog_sha256'])
            for i in missing:
                receive(proc.stdout, stage/str(i), *doc['files'][i][1:])
        if proc.stdout.read(1) or proc.wait(timeout=30):
            raise RuntimeError('SSH transfer failed')
        if not reuse:
            with duckdb.connect(str(catalog)) as con:
                con.execute("UPDATE ducklake_metadata SET value=? WHERE key='data_path'", [base.as_posix()+'/'])
            for i in missing:
                path = base/doc['files'][i][0]
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage/str(i), path)
            count = check(catalog, version, doc['tables'])
            digest = sha(catalog)
            dest = folder/f'{version}-{digest}.ducklake'
            if not dest.exists() or sha(dest) != digest:
                os.replace(catalog, dest)
            old = dict(version=version, sha256=digest, snapshots=count, manifest=manifest, logical=logical,
                       files=len(doc['files']), source=doc['database'])
        (stage/'parquet.json').write_text(json.dumps(known), encoding='utf8')
        os.replace(stage/'parquet.json', index)
        pointer = stage/'current.json'
        old['checked_at'] = datetime.now(timezone.utc).isoformat()
        pointer.write_text(json.dumps(old, indent=2), encoding='utf8')
        os.replace(pointer, folder/'current.json')
    return dict(old, downloaded=len(missing), parquet_bytes=sum(doc['files'][i][1] for i in missing))


def sync(folder, *, market=False):
    folder = folder.resolve()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = folder/'.topton-reader'
    if not marker.exists() and any(folder.iterdir()):
        raise ValueError('Choose an empty dedicated directory outside the working lake')
    with marker.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
               '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
               'topton', 'cd ~/moex-trial && runtime/bin/python reader_export.py']
        if market:
            ssh[-1] = 'cd ~/moex-trial && runtime/bin/python /data/moex/transition/reader_export.py --market'
        with subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                return publish(folder, proc, market=market)
            finally:
                if proc.poll() is None:
                    proc.kill()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--market', action='store_true')
    args = parser.parse_args()
    print(json.dumps(sync(args.folder, market=args.market), indent=2))
