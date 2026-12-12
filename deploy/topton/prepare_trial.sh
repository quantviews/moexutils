#!/usr/bin/env bash
# Run only after SSH transfer to pg36163 has completed. Never write into that reference.
set -euo pipefail
umask 077
cd "$HOME/moex-trial"
export PATH="$PWD/pg/usr/lib/postgresql/17/bin:$PWD/runtime/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/pg/usr/lib/x86_64-linux-gnu"
export PGHOST="$PWD/socket" PGPORT=55432 PGDATABASE=moex_trial
test ! -e run36163
(cd pg36163 && sha256sum --quiet -c SHA256SUMS && sha256sum --quiet -c INPUTS)
psql -X -v ON_ERROR_STOP=1 -At -F '|' > references.tsv <<'SQL'
WITH files AS (
  SELECT table_id,path,path_is_relative,file_size_bytes FROM ducklake_data_file
  UNION ALL SELECT table_id,path,path_is_relative,file_size_bytes FROM ducklake_delete_file
)
SELECT DISTINCT s.path||t.path||f.path, f.file_size_bytes,
       s.path_is_relative AND t.path_is_relative AND f.path_is_relative
FROM files f LEFT JOIN ducklake_table t USING(table_id)
LEFT JOIN ducklake_schema s USING(schema_id);
SQL
python - <<'PY'
from pathlib import Path
base = Path('pg36163/data/lake').resolve()
rows = Path('references.tsv').read_text().splitlines()
if not rows:
    raise RuntimeError('No historical files')
for row in rows:
    name, size, relative = row.split('|')
    path = (base/name).resolve(strict=True)
    if relative != 't' or not path.is_relative_to(base) or path.stat().st_size != int(size):
        raise RuntimeError('Historical file mismatch: ' + name)
print('Verified historical file references', len(rows))
PY
cp -a --reflink=auto pg36163 run36163
createdb moex_run36163
pg_restore --exit-on-error --single-transaction --no-owner --no-acl -d moex_run36163 pg36163/catalog.dump
psql -X -v ON_ERROR_STOP=1 -d moex_run36163 -c "UPDATE ducklake_metadata SET value='$PWD/run36163/data/lake/' WHERE key='data_path' AND value='F:/moex-data/lake/'"
printf '%s:55432:moex_run36163:%s:peer-only\n' "$PGHOST" "$(id -un)" > run36163/peer.pgpass
(cd run36163 && sha256sum --quiet -c SHA256SUMS && sha256sum --quiet -c INPUTS)
python relocate_queue.py moex_run36163
touch run36163/verified
