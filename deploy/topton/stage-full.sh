#!/usr/bin/env bash
# Restore a trusted Windows full.tar to a new offline catalog. Never repoint the writer.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
archive=$(realpath -e "${1:?full.tar}")
digest=${2:?trusted sha256}
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
findmnt -n --mountpoint /data --source /dev/mapper/ubuntu--vg-data >/dev/null
test "$(realpath -e /data/moex)" = /data/moex
test "$(df -B1 --output=avail /data | tail -1)" -gt "$((2*$(stat -c %s "$archive")))"
test "$(sha256sum < "$archive" | cut -d' ' -f1)" = "$digest"
target=$(mktemp -d /data/moex/candidate.XXXXXXXX)
echo "$target"
cd "$target"
base="$HOME/moex-trial"
export PATH="$base/pg/usr/lib/postgresql/17/bin:/data/moex/transition/env/bin:$PATH"
export LD_LIBRARY_PATH="$base/pg/usr/lib/x86_64-linux-gnu" TZ=Europe/Moscow
export PGHOST="$target/socket" PGPORT=55443 PGDATABASE=moex_market PGUSER="$(id -un)"
export PGPASSFILE="$target/peer.pgpass" MOEX_DATA_ROOT="$target/data"
export MOEX_PG_HOST="$PGHOST" MOEX_PG_PORT="$PGPORT" MOEX_PG_DATABASE="$PGDATABASE" MOEX_PG_USER="$PGUSER"
unset PGPASSWORD PGHOSTADDR PGSERVICE MOEX_LAKE_CATALOG MOEX_READ_REPLICA PYTHONPATH
python - "$archive" <<'PY'
import sys, tarfile, hashlib
from pathlib import Path
count = 0
with tarfile.open(sys.argv[1], 'r:') as tar:
    for m in tar:
        p = Path(m.name)
        if p.is_absolute() or '..' in p.parts or not p.parts or (
                p.parts[0] != 'data' and m.name not in ('catalog.dump','expected.json')):
            raise ValueError('Unsafe archive path')
        if m.isdir():
            p.mkdir(exist_ok=True, parents=True)
            continue
        if not m.isfile():
            raise ValueError('Unexpected archive member type')
        p.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with p.open('xb') as f, tar.extractfile(m) as source:
            while block := source.read(1024**2):
                h.update(block)
                f.write(block)
        with p.open('rb') as f:
            if p.stat().st_size != m.size or hashlib.file_digest(f, 'sha256').digest() != h.digest():
                raise ValueError('Restore mismatch')
        count += 1
print('Restored and verified', count, 'files')
PY
test ! -e data/nightly-writer
mkdir socket
printf '%s:55443:moex_market:%s:peer-only\n' "$PGHOST" "$PGUSER" > "$PGPASSFILE"
initdb --locale=C.UTF-8 -D cluster --auth-local=peer --auth-host=reject >/dev/null
printf "listen_addresses=''\nport=55443\nunix_socket_directories='%s'\nunix_socket_permissions=0700\n" "$PGHOST" >> cluster/postgresql.conf
pg_ctl -D "$target/cluster" -l "$target/postgres.log" -w start
trap 'pg_ctl -D "$target/cluster" -w stop' EXIT
createdb --maintenance-db=postgres "$PGDATABASE"
test "$(psql -XwAt -c 'show data_directory')" = "$target/cluster"
pg_restore --exit-on-error --single-transaction --no-owner --no-acl -d "$PGDATABASE" catalog.dump
psql -Xw -v ON_ERROR_STOP=1 -v root="$target/data/lake/" <<'SQL'
UPDATE ducklake_metadata SET value=:'root'
 WHERE key='data_path' AND value='F:/moex-data/lake/';
SELECT 1 / ((count(*)=1)::int) FROM ducklake_metadata WHERE key='data_path' AND value=:'root';
SQL
python - "$here" <<'PY'
import os, sys, subprocess
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from relocate_queue import relocate_copy
base = Path.cwd()/'data/lake'
cmd = ['psql','-XwAt','-v','ON_ERROR_STOP=1']
relocate_copy(base, cmd, os.environ.copy())
rows = subprocess.check_output(cmd+['-c', """
WITH files AS (
 SELECT table_id,path,path_is_relative,file_size_bytes FROM ducklake_data_file UNION ALL
 SELECT table_id,path,path_is_relative,file_size_bytes FROM ducklake_delete_file
)
SELECT DISTINCT s.path||t.path||f.path, f.file_size_bytes,
       s.path_is_relative AND t.path_is_relative AND f.path_is_relative
FROM files f LEFT JOIN ducklake_table t USING(table_id)
LEFT JOIN ducklake_schema s USING(schema_id)
"""], text=True).splitlines()
if not rows:
    raise ValueError('Missing historical references')
for row in rows:
    name,size,relative = row.split('|')
    path = (base/name).resolve(strict=True)
    if relative != 't' or not path.is_relative_to(base) or path.stat().st_size != int(size):
        raise ValueError('Invalid historical reference')
for row in subprocess.check_output(cmd+['-c', 'select path,path_is_relative from ducklake_files_scheduled_for_deletion'], text=True).splitlines():
    name,rel = row.split('|')
    path = Path(name) if rel == 'f' else base/name
    if not path.resolve(strict=True).is_relative_to(base):
        raise ValueError('External cleanup path')
print('Historical files',len(rows))
PY
cd /data/moex/transition/release/finance/moexutils
python "$here/compare_lake.py" "$target/actual.json"
python "$here/handoff_check.py" "$target/expected.json" "$target/actual.json" "$target/data"
cmp "$target/expected.json" "$target/actual.json"
echo "$digest" > "$target/verified-source.sha256"
echo "Verified $target"
