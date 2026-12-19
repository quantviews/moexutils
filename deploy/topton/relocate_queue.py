"""Translate Windows cleanup paths only in the isolated local PostgreSQL copies."""
import argparse
import os
from pathlib import Path
import subprocess

BASE = Path.home()/'moex-trial'
FOLDERS = {'moex_trial': 'pg36163', 'moex_run36163': 'run36163', 'moex_restore36163': 'run36163'}
OLD = 'F:/moex-data/lake/'
TRIAL_VOLUME = Path('/data/moex/trial')


def validate_paths(root, queued, active):
    physical = root.resolve(strict=True)
    if physical != root:
        allowed = {BASE/name/'data/lake': TRIAL_VOLUME/name/'data/lake'
                   for name in (*FOLDERS.values(), 'nas_20261213_132030')}
        if (allowed.get(root) != physical or root.is_symlink()
                or root.parent.parent.resolve() != root.parent.parent):
            raise ValueError('Unexpected root')
        root = physical
    for full in queued:
        if not full.startswith(OLD):
            raise ValueError('Unexpected Windows prefix')
        relative = full[len(OLD):]
        if not relative.startswith('main/') or not relative.endswith('.parquet') or '\\' in relative:
            raise ValueError('Unexpected file type')
        path = root/relative
        if not path.is_file() or path.resolve(strict=True) != path or path in active or '..' in path.parts:
            raise ValueError('Missing, active or unsafe path')


def relocate(database):
    folder = BASE/FOLDERS[database]
    root = folder/'data/lake'
    if not (folder/'SHA256SUMS').is_file():
        raise ValueError('No transfer manifest')
    env = dict(os.environ, LD_LIBRARY_PATH=str(BASE/'pg/usr/lib/x86_64-linux-gnu'))
    cmd = [str(BASE/'pg/usr/lib/postgresql/17/bin/psql'), '-X', '-w', '-h', str(BASE/'socket'),
           '-p', '55432', '-d', database, '-v', 'ON_ERROR_STOP=1', '-At']
    relocate_copy(root, cmd, env)


def relocate_copy(root, cmd, env):

    def query(sql):
        return subprocess.check_output(cmd+['-c', sql], env=env, text=True).splitlines()

    location = str(root)+'/'
    if query("SELECT value FROM ducklake_metadata WHERE key='data_path'") != [location]:
        raise ValueError('Not a local trial')
    pending = "ducklake_files_scheduled_for_deletion"
    rows = query(f"SELECT path FROM {pending} WHERE NOT path_is_relative AND path LIKE 'F:/%'")
    if not rows:
        print('Already local')
        return
    active = query("""
        WITH files AS (SELECT table_id,path FROM ducklake_data_file UNION ALL
                       SELECT table_id,path FROM ducklake_delete_file)
        SELECT DISTINCT s.path||t.path||f.path FROM files f JOIN ducklake_table t USING(table_id)
        JOIN ducklake_schema s USING(schema_id)
    """)
    validate_paths(root, rows, {(root/p).resolve() for p in active})
    if len(set(rows)) != len(rows):
        raise ValueError('Duplicate cleanup paths')
    # Update only the validated set, never touch files or scheduled timestamps.
    sql = f"""BEGIN;
    LOCK TABLE {pending}, ducklake_metadata, ducklake_data_file, ducklake_delete_file IN SHARE ROW EXCLUSIVE MODE;
    CREATE TEMP TABLE relocated(old text PRIMARY KEY, new text UNIQUE) ON COMMIT DROP;
    COPY relocated FROM STDIN;
"""
    for path in rows:
        if any(c in path + location for c in '\t\n\r\\'):
            raise ValueError('Invalid COPY field')
        sql += path + '\t' + location + path[len(OLD):] + '\n'
    sql += f"""\\.
    UPDATE {pending} q SET path=r.new FROM relocated r
    WHERE NOT q.path_is_relative AND q.path=r.old
      AND (SELECT value FROM ducklake_metadata WHERE key='data_path')=:'root';
    SELECT 1 / ((count(*)={len(rows)})::int) FROM {pending} q JOIN relocated r ON q.path=r.new;
    COMMIT;"""
    subprocess.run(cmd+['-v', 'root='+location], input=sql, text=True, env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', choices=FOLDERS)
    relocate(parser.parse_args().database)
