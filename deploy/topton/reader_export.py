"""SSH stdio exporter for the isolated TOPTON lake. No listener or SQL input."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import duckdb

HOME = Path.home()/'moex-trial'
ROOT = HOME/'run36163/data/lake'
TRIAL_VOLUME = Path('/data/moex/trial')
DB = 'moex_run36163'
SOCKET = HOME/'socket'
PORT = 55432


def physical_root():
    physical = ROOT.resolve(strict=True)
    if physical != ROOT and not (
            ROOT == HOME/'run36163/data/lake' and ROOT.parent.parent.resolve() == ROOT.parent.parent
            and physical == TRIAL_VOLUME/'run36163/data/lake' and not ROOT.is_symlink()):
        raise ValueError('Unexpected lake root')
    return physical


def inline_columns(db):
    # PostgreSQL DuckLake encodes UTF-8 as BYTEA and temporal values as text.
    # Native DuckDB catalogs need their exact logical types, including int8.
    casts = {'varchar': 'decode({})', 'date': '{}::DATE', 'timestamp': '{}::TIMESTAMP',
             'timestamptz': '{}::TIMESTAMPTZ', 'int8': '{}::TINYINT', 'int64': '{}::BIGINT',
             'float64': '{}::DOUBLE', 'boolean': '{}::BOOLEAN'}
    changes = {}
    rows = db.execute("""SELECT DISTINCT t.table_name, c.column_name, c.column_type
        FROM src.public.ducklake_column c JOIN src.public.ducklake_inlined_data_tables t USING(table_id)
        JOIN information_schema.columns i ON i.table_catalog='src' AND i.table_schema='public'
        AND i.table_name=t.table_name AND lower(c.column_name)=lower(i.column_name)""").fetchall()
    for table, col, kind in rows:
        quoted = '"' + col.replace('"', '""') + '"'
        changes.setdefault(table, []).append(casts[kind].format(quoted) + ' AS ' + quoted)
    return changes


def fingerprints(db, version):
    rows = db.execute("""SELECT table_name FROM information_schema.tables
        WHERE table_catalog='lake' AND table_type='BASE TABLE'""").fetchall()
    result = {}
    for name, in rows:
        table = '"' + name.replace('"', '""') + '"'
        result[name] = db.execute(f"""SELECT count(*),sum(hash(x)::HUGEINT),bit_xor(hash(x))
            FROM (SELECT * FROM lake.{table} AT (VERSION => {int(version)})) x""").fetchone()
    return result


def export(folder, output, commands):
    catalog = folder/'catalog.ducklake'
    with duckdb.connect() as db:
        db.execute("LOAD postgres")
        db.execute(f"ATTACH 'dbname={DB} host={SOCKET} port={PORT}' AS src (TYPE postgres, READ_ONLY)")
        db.execute(f"ATTACH '{catalog}' AS dst")
        db.execute('BEGIN')
        replacements = inline_columns(db)
        version = db.execute('SELECT max(snapshot_id) FROM src.public.ducklake_snapshot').fetchone()[0]
        names = db.execute("""SELECT table_name FROM information_schema.tables
            WHERE table_catalog='src' AND table_schema='public' AND table_type='BASE TABLE'""").fetchall()
        for name, in names:
            if not re.fullmatch(r'ducklake_[a-zA-Z0-9_]+', name):
                raise ValueError('Unexpected public table')
            if name in replacements:
                expr = ', '.join(replacements[name])
                db.execute(f'CREATE TABLE dst."{name}" AS SELECT * REPLACE ({expr}) FROM src.public."{name}"')
            elif name == 'ducklake_files_scheduled_for_deletion':
                db.execute(f'CREATE TABLE dst."{name}" AS FROM src.public."{name}" LIMIT 0')
            else:
                db.execute(f'CREATE TABLE dst."{name}" AS FROM src.public."{name}"')
        db.execute('COMMIT')
        if db.execute("SELECT value FROM dst.ducklake_metadata WHERE key='data_path'").fetchall() != [(str(ROOT)+'/',)]:
            raise ValueError('Unexpected lake path')
        rows = db.execute("""
            WITH files AS (SELECT table_id,path,path_is_relative,file_size_bytes FROM dst.ducklake_data_file
                           UNION ALL SELECT table_id,path,path_is_relative,file_size_bytes FROM dst.ducklake_delete_file)
            SELECT DISTINCT s.path||t.path||f.path, f.file_size_bytes,
                s.path_is_relative AND t.path_is_relative AND f.path_is_relative
            FROM files f LEFT JOIN dst.ducklake_table t USING(table_id)
            LEFT JOIN dst.ducklake_schema s USING(schema_id) ORDER BY 1
        """).fetchall()
        db.execute('DETACH dst')
        if db.execute('SELECT max(snapshot_id) FROM src.public.ducklake_snapshot').fetchone()[0] != version:
            raise RuntimeError('Source changed during export')
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute(f"ATTACH 'ducklake:postgres:dbname={DB} host={SOCKET} port={PORT}' AS lake (READ_ONLY)")
        expected = fingerprints(db, version)
    physical = physical_root()
    files = []
    for name, size, relative in rows:
        path = physical/name
        if (not relative or Path(name).is_absolute() or path.resolve(strict=True) != path
                or not path.is_relative_to(physical) or path.suffix != '.parquet'):
            raise ValueError('Unexpected file path')
        if path.stat().st_size != size:
            raise ValueError('Unexpected size')
        with path.open('rb') as f:
            files.append([name, size, hashlib.file_digest(f, 'sha256').hexdigest()])
    doc = dict(schema=2, database=DB, version=version, duckdb=duckdb.__version__, files=files, tables=expected,
               catalog_size=catalog.stat().st_size, catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest())
    output.write(json.dumps(doc).encode()+b'\n')
    output.flush()
    request = json.loads(commands.readline(2_000_000))
    if request is None:
        return
    if not isinstance(request, list) or len(request) > len(files) or any(
            type(i) is not int or not 0 <= i < len(files) for i in request) or request != sorted(set(request)):
        raise ValueError('Invalid file indexes')
    for path in [catalog, *(physical/files[i][0] for i in request)]:
        with path.open('rb') as f:
            shutil.copyfileobj(f, output, 1024*1024)


if __name__ == '__main__':
    if sys.argv[1:] == ['--market']:
        ROOT = Path('/data/moex/market/data/lake')
        SOCKET = Path('/data/moex/market/socket')
        PORT, DB = 55439, 'moex_market'
    elif sys.argv[1:]:
        raise SystemExit('Unexpected arguments')
    with tempfile.TemporaryDirectory(dir=HOME) as temp:
        export(Path(temp), sys.stdout.buffer, sys.stdin.buffer)
