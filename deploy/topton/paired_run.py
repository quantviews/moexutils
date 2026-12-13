"""Run a single full update on one side of the isolated Windows/TOPTON comparison."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time

WIN = os.name == 'nt'
PRIMARY = Path('F:/moex-rehearsal/pair-36163' if WIN else '/data/moex/market')
SECOND = Path('F:/moex-rehearsal/pair-36163-b' if WIN else '/data/moex/validation')
ROOT = SECOND if Path(__file__).resolve().parent == SECOND else PRIMARY
BASE = Path.home() / 'moex-trial'
BIN = Path('C:/Program Files/PostgreSQL/17/bin') if WIN else BASE/'pg/usr/lib/postgresql/17/bin'
PG = ROOT/'cluster'
DATA = ROOT/'data'
PROJECT = ROOT/'finance/moexutils'
HOST = '127.0.0.1' if WIN else str(ROOT/'socket')
PORT = '55440' if ROOT == SECOND else '55439'
USER = 'moex_pair' if WIN else 'marcel'
DB = 'moex_market'
OLD = 'F:/moex-data/lake/'


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PG', 'MOEX_', 'PYTHONPATH'))}
    env.pop('TZ', None)
    env.update(PGHOST=HOST, PGPORT=PORT, PGUSER=USER, PGDATABASE=DB,
               PGPASSFILE=str(ROOT/'private.pgpass'), MOEX_DATA_ROOT=str(DATA),
               MOEX_PG_BIN=str(BIN), MOEX_PG_USER=USER, MOEX_PG_DATABASE=DB,
               MOEX_PG_HOST=HOST, MOEX_PG_PORT=PORT, MOEX_NO_NOTIFY='1',
               MOEX_BACKUP_DIR=str(ROOT/'dumps'), PYTHONUTF8='1')
    if not WIN:
        env.update(TZ='Europe/Moscow', LD_LIBRARY_PATH=str(BASE/'pg/usr/lib/x86_64-linux-gnu'),
                   REQUESTS_CA_BUNDLE=str(BASE/'moex.pem'))
    return env


def pg(tool, *args, stdin=None):
    if tool == 'pg_ctl':
        # A Windows server can inherit a pipe and hold it open after pg_ctl exits.
        subprocess.run([str(BIN/tool), *args], env=environment(), cwd=ROOT, timeout=120,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    return subprocess.check_output([str(BIN/tool), *args], env=environment(),
                                   text=True, input=stdin, cwd=ROOT, timeout=180).strip()


def sql(query):
    return pg('psql', '-X', '-w', '-At', '-v', 'ON_ERROR_STOP=1', '-c', query)


def init():
    if PG.exists() or (ROOT/'private.pgpass').exists():
        raise RuntimeError('Cluster already exists')
    password = secrets.token_hex(32) if WIN else 'peer-only'
    if WIN:
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            pw = Path(folder)/'init'
            pw.write_text(password+'\n', encoding='ascii')
            pg('initdb', '-D', str(PG), '-U', USER, '-E', 'UTF8', '--locale=C',
               '--auth=scram-sha-256', '--pwfile='+str(pw))
        options = "listen_addresses='127.0.0.1'"
    else:
        Path(HOST).mkdir(mode=0o700)
        pg('initdb', '-D', str(PG), '-U', USER, '-E', 'UTF8', '--locale=C.UTF-8',
           '--auth-local=peer', '--auth-host=reject')
        options = f"listen_addresses=''\nunix_socket_directories='{HOST}'\nunix_socket_permissions=0700"
    with (ROOT/'private.pgpass').open('x', encoding='utf8') as f:
        f.write(f'{HOST}:{PORT}:*:{USER}:{password}\n')
    with (PG/'postgresql.conf').open('a', encoding='utf8') as f:
        f.write(f"\n{options}\nport={PORT}\ntimezone='Europe/Moscow'\n")


def prepare():
    if Path(pg('psql','-X','-At','-d','postgres','-c','show data_directory')).resolve() != PG:
        raise RuntimeError('Wrong server')
    pg('createdb', '--maintenance-db=postgres', DB)
    pg('pg_restore', '--no-owner', '--no-acl', '--single-transaction', '--exit-on-error',
       '-d', DB, str(ROOT/'catalog.dump'))
    location = (DATA/'lake').as_posix()+'/'
    if sql("SELECT value FROM ducklake_metadata WHERE key='data_path'") != OLD:
        raise RuntimeError('Wrong source')
    queue = 'ducklake_files_scheduled_for_deletion'
    pending = sql(f"SELECT path FROM {queue} WHERE NOT path_is_relative").splitlines()
    if any(not p.startswith(OLD+'main/') or '..' in p or '\\' in p
           or not p.endswith('.parquet') for p in pending):
        raise RuntimeError('Unsafe cleanup queue')
    sql(f"""BEGIN;
      UPDATE ducklake_metadata SET value='{location}' WHERE key='data_path';
      UPDATE {queue} SET path='{location}'||substr(path,{len(OLD)+1}) WHERE NOT path_is_relative;
      COMMIT""")
    print('Relocated', len(pending), flush=True)


def validate():
    if Path(sql('show data_directory')).resolve() != PG:
        raise RuntimeError('Wrong PGDATA')
    root = DATA/'lake'
    if sql("SELECT value FROM ducklake_metadata WHERE key='data_path'") != root.as_posix()+'/':
        raise RuntimeError('External root')
    active = sql("""WITH files AS (
        SELECT table_id,path,path_is_relative FROM ducklake_data_file UNION ALL
        SELECT table_id,path,path_is_relative FROM ducklake_delete_file)
        SELECT DISTINCT s.path||t.path||f.path, s.path_is_relative AND t.path_is_relative AND f.path_is_relative
        FROM files f LEFT JOIN ducklake_table t USING(table_id)
        LEFT JOIN ducklake_schema s USING(schema_id)""").splitlines()
    pending = sql('SELECT path,path_is_relative FROM ducklake_files_scheduled_for_deletion').splitlines()
    seen = set()
    for row in active + pending:
        path, relative = row.split('|')
        item = root/path if relative == 't' else Path(path)
        if (item in seen or '..' in item.parts or not item.is_relative_to(root)
                or item.resolve(strict=True) != item or item.suffix != '.parquet'):
            raise RuntimeError('Invalid or overlapping cleanup paths')
        seen.add(item)
    if not active or sql('select max(snapshot_id) from ducklake_snapshot') != '36163':
        raise RuntimeError('Unexpected starting point')
    print('Verified live and queued paths', len(active), len(pending), flush=True)


def inspect(stage):
    out = ROOT/(stage+'.json')
    subprocess.run([sys.executable, str(ROOT/'compare_lake.py'), str(out)], cwd=PROJECT,
                   env=environment(), check=True, timeout=600)
    return json.loads(out.read_bytes())


def main(action):
    if not WIN:
        os.umask(0o077)
        if subprocess.check_output(['findmnt','-no','SOURCE','/data'], text=True).strip() != '/dev/mapper/ubuntu--vg-data':
            raise RuntimeError('Data volume missing')
    for p in [ROOT, DATA/'lake', PROJECT/'update_data.py', ROOT/'SHA256SUMS', ROOT/'verified-inputs']:
        if p.resolve(strict=True) != p:
            raise RuntimeError('Unexpected path')
    if action == 'check':
        if not (ROOT/'after.json').is_file():
            raise RuntimeError('No completed run')
    elif action == 'prepare':
        init()
    elif action not in ('resume-init', 'update') or (ROOT/'update.log').exists():
        raise ValueError('Use prepare or a single update')
    pg('pg_ctl','-D',str(PG),'-l',str(ROOT/'postgres.log'),'-w','start')
    try:
        if action == 'check':
            if (Path(sql('show data_directory')).resolve() != PG or
                    sql("SELECT value FROM ducklake_metadata WHERE key='data_path'") != (DATA/'lake').as_posix()+'/'):
                raise RuntimeError('Wrong cluster or lake')
            if inspect('readback') != json.loads((ROOT/'after.json').read_bytes()):
                raise RuntimeError('Data changed after run')
            return
        if action != 'update':
            prepare()
        validate()
        if action != 'update':
            if inspect('before') != json.loads((ROOT/'expected.json').read_bytes()):
                raise RuntimeError('Reference mismatch')
            return
        before = json.loads((ROOT/'before.json').read_bytes())
        if before != json.loads((ROOT/'expected.json').read_bytes()):
            raise RuntimeError('Unverified baseline')
        start = time.monotonic()
        with (ROOT/'update.log').open('xb') as log:
            proc = subprocess.run([sys.executable,'-u','update_data.py'], cwd=PROJECT,
                                  env=environment(), stdout=log, stderr=subprocess.STDOUT, timeout=2700)
        summary = """from moexutils import lake
with lake.session(read_only=True, initialize_if_missing=False) as con:
    row=con.execute("SELECT mode,status,issues FROM lake.update_runs ORDER BY run_id DESC LIMIT 1").fetchone()
    print(*row,sep='|')
"""
        status = subprocess.check_output([sys.executable,'-c',summary], cwd=PROJECT,
                                         env=environment(),text=True,timeout=60).strip()
        print(proc.returncode, status, int(time.monotonic()-start), flush=True)
        after = inspect('after')
        if (proc.returncode or not status.startswith(('update|issues|','update|ok|'))
                or before['pins'] != after['pins'] or not list((ROOT/'dumps').glob('*.dump'))
                or after['tables']['update_runs'][0] != before['tables']['update_runs'][0]+1):
            raise RuntimeError('Incomplete nightly update')
    finally:
        pg('pg_ctl','-D',str(PG),'-w','stop')


if __name__ == '__main__':
    main(sys.argv[1])
