#!/usr/bin/env bash
# Only for a trusted full MOEX archive in a fresh, private trial folder.
set -euo pipefail
umask 077
name=${1:?nas_YYYYMMDD_HHMMSS}
digest=${2:?trusted SHA-256 from the Windows backup}
[[ "$name" =~ ^nas_[0-9]{8}_[0-9]{6}$ && "$digest" =~ ^[0-9a-f]{64}$ ]]
base="$HOME/moex-trial"
target="$base/$name"
cd "$target"
[[ "$(pwd -P)" == "$target" && ! -e data && ! -e catalog.dump ]]
printf '%s  full.tar\n' "$digest" | sha256sum --check -
export PATH="$base/pg/usr/lib/postgresql/17/bin:$base/runtime/bin:$PATH"
export LD_LIBRARY_PATH="$base/pg/usr/lib/x86_64-linux-gnu"
export PGHOST="$base/socket" PGPORT=55432 PGDATABASE="moex_$name"
export MOEX_DATA_ROOT="$target/data" MOEX_PG_HOST="$PGHOST" MOEX_PG_PORT="$PGPORT"
export MOEX_PG_DATABASE="$PGDATABASE" MOEX_PG_USER="$(id -un)" TZ=Europe/Moscow
unset MOEX_LAKE_CATALOG MOEX_READ_REPLICA
tar --no-same-owner --no-same-permissions -xf full.tar
python - <<'PY'
from pathlib import Path
import hashlib
import tarfile

count = size = 0
with tarfile.open('full.tar') as archive:
    for member in archive:
        if member.isdir():
            continue
        path = Path(member.name)
        if not member.isfile() or not path.is_file() or path.stat().st_size != member.size:
            raise ValueError('Missing or invalid file')
        with archive.extractfile(member) as original, path.open('rb') as restored:
            if hashlib.file_digest(original, 'sha256').digest() != hashlib.file_digest(restored, 'sha256').digest():
                raise ValueError('Content mismatch')
        count += 1
        size += member.size
print('Restored files verified (including dump and fingerprints):', count, size)
PY
createdb --maintenance-db=postgres "$PGDATABASE"
pg_restore --exit-on-error --single-transaction --no-owner --no-acl -d "$PGDATABASE" catalog.dump
psql -X -v ON_ERROR_STOP=1 -v root="$target/data/lake/" <<'SQL'
UPDATE ducklake_metadata SET value=:'root'
 WHERE key='data_path' AND value='F:/moex-data/lake/';
SELECT 1 / ((count(*)=1)::int) FROM ducklake_metadata
 WHERE key='data_path' AND value=:'root';
SQL
printf '%s:55432:%s:%s:peer-only\n' "$PGHOST" "$PGDATABASE" "$MOEX_PG_USER" > peer.pgpass
export PGPASSFILE="$target/peer.pgpass"
python - <<'PY'
import os
from pathlib import Path
import subprocess
import relocate_queue

db = os.environ['PGDATABASE']
relocate_queue.FOLDERS[db] = Path.cwd().name
relocate_queue.relocate(db)
rows = subprocess.check_output(['psql', '-X', '-At', '-v', 'ON_ERROR_STOP=1', '-c', """
WITH files AS (
  SELECT table_id,path,path_is_relative,file_size_bytes FROM ducklake_data_file
  UNION ALL SELECT table_id,path,path_is_relative,file_size_bytes FROM ducklake_delete_file
)
SELECT DISTINCT s.path||t.path||f.path, f.file_size_bytes,
       s.path_is_relative AND t.path_is_relative AND f.path_is_relative
FROM files f LEFT JOIN ducklake_table t USING(table_id)
LEFT JOIN ducklake_schema s USING(schema_id)
"""], text=True).splitlines()
if not rows:
    raise ValueError('Missing file references')
base = Path.cwd()/'data/lake'
for row in rows:
    path, size, relative = row.split('|')
    p = (base/path).resolve(strict=True)
    if relative != 't' or not p.is_relative_to(base) or p.stat().st_size != int(size):
        raise ValueError('Invalid historical file reference')
print('Historical file references verified:', len(rows))
PY
cd "$base/run36163/finance/moexutils"
python "$target/compare_lake.py" "$target/actual.json"
cmp "$target/expected.json" "$target/actual.json"
echo "Verified $PGDATABASE"
