"""Make a disposable, independent DuckLake from one read-only snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from moexutils import lake


def clone(target):
    repo = Path(__file__).resolve().parents[1]
    source = Path(lake.DATA_ROOT).resolve()
    target = target.resolve()
    if any(target.is_relative_to(p) for p in (source, repo, repo.parent/'dividends')):
        raise ValueError('Place rehearsal outside the working data and source trees')
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    dest = target/'moexutils'
    dest.mkdir()
    for folder in ('metadata', 'moexutils'):
        shutil.copytree(repo/folder, dest/folder, ignore=shutil.ignore_patterns('__pycache__', '.env', '*.pyc'))
    shutil.copy2(repo/'update_data.py', dest)
    for folder in ('metadata', 'data'):
        shutil.copytree(repo.parent/'dividends'/folder, target/'dividends'/folder)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (target/'dividends/data').glob('*.csv')}
    if not hashes:
        raise ValueError('Missing dividends')
    data = target/'data'
    data.mkdir()
    cat = lake._sql_str('ducklake:' + (data/'catalog.ducklake').as_posix())
    location = lake._sql_str((data/'lake').as_posix() + '/')
    counts = {}
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='6GB'")
        con.execute(f"ATTACH {cat} AS rehearsal (DATA_PATH {location})")
        version = int(con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0])
        print('Source snapshot', version, flush=True)
        for name in lake.tables(con):
            table = '"' + name.replace('"', '""') + '"'
            src = f'lake.{table} AT (VERSION => {version})'
            dst = f'rehearsal.{table}'
            con.execute(f'CREATE TABLE {dst} AS SELECT * FROM {src} LIMIT 0')
            if name in lake.PARTITIONED_BY_YEAR:
                con.execute(f'ALTER TABLE {dst} SET PARTITIONED BY (year(date))')
            con.execute(f'INSERT INTO {dst} SELECT * FROM {src}')
            count = con.execute(f'SELECT count(*) FROM {src}').fetchone()[0]
            if count != con.execute(f'SELECT count(*) FROM {dst}').fetchone()[0]:
                raise RuntimeError(name)
            counts[name] = count
            print(name, count, flush=True)
        con.execute('DETACH rehearsal')
    for folder in ('raw', 'reference', 'observations', 'specifications'):
        if (source/folder).is_dir():
            shutil.copytree(source/folder, data/folder)
    (target/'copy.json').write_text(json.dumps(dict(source_snapshot=version, counts=counts, dividends=hashes),
                                              indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    clone(parser.parse_args().target)
