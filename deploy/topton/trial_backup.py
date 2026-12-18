"""Prepare a private supplemental backup in a NEW directory during a writer freeze."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess


# Include expired versions. A retained historical snapshot can still reference them.
CATALOG_SQL = """
WITH files AS (
    SELECT 'data' AS kind, table_id, path, path_is_relative, file_size_bytes,
           record_count AS rows, footer_size, file_format AS fmt FROM ducklake_data_file
    UNION ALL
    SELECT 'delete', table_id, path, path_is_relative, file_size_bytes,
           delete_count, footer_size, format FROM ducklake_delete_file
)
SELECT json_build_array(kind, s.path || t.path || f.path,
       s.path_is_relative AND t.path_is_relative AND f.path_is_relative,
       file_size_bytes, rows, footer_size, fmt)
FROM files f LEFT JOIN ducklake_table t USING(table_id)
LEFT JOIN ducklake_schema s USING(schema_id)
UNION ALL
SELECT json_build_array('queue', path, path_is_relative, NULL, NULL, NULL, NULL)
FROM ducklake_files_scheduled_for_deletion
"""


def catalog_files(db, logical):
    output = pg('psql', '-XwAt', '-v', 'ON_ERROR_STOP=1', '-d', db, '-c', CATALOG_SQL)
    records = set()
    for line in output.splitlines():
        kind, path, relative, size, rows, footer, fmt = json.loads(line)
        if kind == 'queue' and relative is False:
            path = Path(path).relative_to(logical / 'lake').as_posix()
        elif relative is not True:
            raise ValueError('Non-relative catalog reference')
        if (not path or not path.endswith('.parquet') or Path(path).is_absolute()
                or any(part in ('', '.', '..') for part in path.split('/'))):
            raise ValueError('Invalid catalog path')
        if kind != 'queue' and (fmt != 'parquet' or any(
                type(x) is not int or x <= 0 for x in (size, rows, footer))):
            raise ValueError('Invalid catalog metadata')
        records.add((kind, 'lake/' + path, size, rows, footer))
    if not any(r[0] == 'data' for r in records):
        raise ValueError('No catalog data files')
    return records


def inspect_parquet(f, key):
    import pyarrow.parquet as pq

    try:
        size = os.fstat(f.fileno()).st_size
        if not size:
            raise ValueError('Empty file')
        parquet = pq.ParquetFile(f, page_checksum_verification=True)
        meta = parquet.metadata
        if not meta.num_columns or (key.startswith('lake/') and not meta.num_rows):
            raise ValueError('Empty lake file or missing schema')
        # A readable footer alone does not prove that the compressed pages decode.
        rows = 0
        for batch in parquet.iter_batches(batch_size=32768, use_threads=False):
            batch.validate(full=True)
            rows += batch.num_rows
        if rows != meta.num_rows:
            raise ValueError('Row count mismatch')
        return size, rows, meta.serialized_size
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f'Unreadable Parquet: {key}') from exc


def match_catalogs(mapping, refs, metadata):
    # The same tree may serve several catalogs with different retained snapshots.
    covered = {name: set() for name in metadata}
    for db, name in mapping.items():
        for kind, key, size, rows, footer in refs[db]:
            actual = metadata[name].get(key)
            if actual is None or (kind != 'queue' and actual != (size, rows, footer)):
                raise ValueError(f'Catalog mismatch: {db} {kind} {key}')
            covered[name].add(key)
    for name, files in metadata.items():
        if covered[name] != {key for key in files if key.startswith('lake/')}:
            raise ValueError('Unaccounted lake file')


def inventory(root, metadata=None):
    if root.resolve(strict=True) != root:
        raise ValueError('Unexpected physical root')
    files = {}

    def visit(folder):
        for p in folder.iterdir():
            mode = p.lstat().st_mode
            if (p.name.lower().endswith(('.pem', '.key', '.pgpass', '.p12', '.pfx'))
                    or p.name.lower().startswith(('.env', 'pgpass', '.pgpass', 'id_rsa', 'id_ed25519'))):
                raise ValueError('Sensitive path requires review')
            if stat.S_ISDIR(mode):
                visit(p)
            elif stat.S_ISREG(mode):
                with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as f:
                    key = p.relative_to(root).as_posix()
                    files[key] = hashlib.file_digest(f, 'sha256').hexdigest()
                    if metadata is not None and p.suffix.lower() == '.parquet':
                        f.seek(0)
                        metadata[key] = inspect_parquet(f, key)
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


def check_socket():
    host = os.environ.get('PGHOST', '')
    port = os.environ.get('PGPORT', '')
    if (not host.startswith('/') or ',' in host or not re.fullmatch('[0-9]{1,5}', port)
            or not 1 <= int(port) <= 65535
            or any(os.environ.get(k) for k in ('PGHOSTADDR', 'PGSERVICE', 'PGSERVICEFILE'))):
        raise ValueError('Require one explicit local PostgreSQL socket and port')
    folder = Path(host)
    socket = folder / ('.s.PGSQL.' + port)
    if (folder.resolve(strict=True) != folder or not stat.S_ISSOCK(socket.lstat().st_mode)
            or folder.stat().st_mode & 0o022):
        raise ValueError('Unsafe PostgreSQL socket')


def check_dump(dump):
    toc = pg('pg_restore', '-l', str(dump))
    tables = set(re.findall(r' TABLE DATA public (ducklake_\w+) ', toc))
    required = {'ducklake_metadata', 'ducklake_snapshot', 'ducklake_table',
                'ducklake_data_file', 'ducklake_delete_file'}
    if not required <= tables:
        raise ValueError('Incomplete DuckLake catalog')
    # Parse the full custom archive without connecting to a database.
    pg('pg_restore', '--file', os.devnull, str(dump))
    with dump.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stage(plan, target):
    # The plan is private. Never follow arbitrary links or infer coverage from a parent.
    base = Path(plan['physical_base'])
    logical = Path(plan['logical_base'])
    mapping = plan['catalogs']
    if (len(mapping) != 5 or sorted(Counter(mapping.values()).values()) != [1, 1, 3]
            or any(not re.fullmatch('[a-z][a-z0-9_]*', name)
                   for name in [*mapping, *mapping.values()])):
        raise ValueError('Invalid catalog mapping')
    for p in (logical, base, target.parent):
        if not p.is_absolute() or p.resolve(strict=True) != p:
            raise ValueError('Expected canonical absolute paths')
    if target.is_relative_to(base) or target.is_relative_to(logical):
        raise ValueError('Destination overlaps source')
    check_socket()
    target.mkdir(mode=0o700)

    def checked_roots():
        roots = {}
        for name in sorted(set(mapping.values())):
            src = base / name / 'data'
            link = logical / name / 'data'
            if (src.resolve(strict=True) != src or link.parent.resolve() != link.parent
                    or not link.is_symlink() or link.resolve(strict=True) != src):
                raise ValueError('Wrong trial target')
            roots[name] = src
        return roots

    roots = checked_roots()

    def versions():
        return {db: version(db, logical / name / 'data') for db, name in mapping.items()}

    def references():
        return {db: catalog_files(db, logical / name / 'data') for db, name in mapping.items()}

    start = versions()
    refs = references()
    metadata = {name: {} for name in roots}
    original = {name: inventory(src, metadata[name]) for name, src in roots.items()}
    match_catalogs(mapping, refs, metadata)
    dumps = {}
    for db in mapping:
        dump = target / (db + '.dump')
        pg('pg_dump', '-w', '-Fc', '-f', str(dump), '-d', db)
        dumps[db] = check_dump(dump)
    for name, src in roots.items():
        dest = target / name / 'data'
        shutil.copytree(src, dest, symlinks=True)
    checked_roots()
    for name, src in roots.items():
        if inventory(target / name / 'data') != original[name]:
            raise ValueError('Incomplete copy')
        if inventory(src) != original[name]:
            raise ValueError('Source changed')
    for db, digest in dumps.items():
        dump = target / (db + '.dump')
        if not stat.S_ISREG(dump.lstat().st_mode):
            raise ValueError('Unexpected dump type')
        with os.fdopen(os.open(dump, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError('Staged dump changed')
    if {p.name for p in target.iterdir()} != set(roots) | {db + '.dump' for db in mapping}:
        raise ValueError('Unexpected output entry')
    for name in roots:
        if {p.name for p in (target / name).iterdir()} != {'data'}:
            raise ValueError('Unexpected staged entry')
    checked_roots()
    check_socket()
    if versions() != start or references() != refs:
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
    stage(json.loads(args.plan.read_bytes()), args.target)
