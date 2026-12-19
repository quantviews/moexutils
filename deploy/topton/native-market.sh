#!/usr/bin/env bash
# Manual staging only. This never points at the primary or the market replica.
set -euo pipefail
umask 077
base=/data/moex/transition
target=${1:?isolated stage-full directory}
[[ "$target" =~ ^/data/moex/candidate\.[a-zA-Z0-9]{8}$ ]]
test "$(realpath -e "$target")" = "$target"
test "$(cat "$target/role")" = native-shadow
test -s "$target/verified-source.sha256"
test ! -e "$target/data/nightly-writer"
for part in data data/lake cluster socket; do
    test "$(realpath -e "$target/$part")" = "$target/$part"
done
exec 8>"$target/collection.lock"
flock -n 8
test ! -e "$target/cluster/postmaster.pid"
source "$base/market-native-env.sh"
run=$(mktemp -d "$target/run.XXXXXXXX")
echo "$run"
export MOEX_SERIES_CAPTURE="$run/series"
export MOEX_BACKUP_DIR="$run/dumps"
mkdir "$MOEX_BACKUP_DIR"
cd "$target/finance/moexutils"
pg_ctl -D "$target/cluster" -l "$target/postgres.log" -w start
trap 'pg_ctl -D "$target/cluster" -w stop' EXIT
test "$(psql -XwAt -c 'show data_directory')" = "$target/cluster"
test "$(psql -XwAt -c "select value from ducklake_metadata where key='data_path'")" = "$target/data/lake/"
psql -XwAt -c 'select snapshot_id from ducklake_snapshot order by 1' > "$run/before"
timeout 2700 python -u update_data.py --no-maintenance > "$run/update.log" 2>&1
python "$base/compare_lake.py" "$run/actual.json"
python - "$run" <<'PY'
import hashlib,json,sys
from pathlib import Path
from moexutils import lake
run=Path(sys.argv[1])
ids=set(map(int,(run/'before').read_text().splitlines()))
after=json.loads((run/'actual.json').read_bytes())
expected=json.loads((run.parent/'expected.json').read_bytes())
if not set(expected['pins']) <= set(after['pins']) or not expected['tables'].keys() <= after['tables'].keys():
    raise ValueError('Missing source pins or tables')
for receipt in (run/'series').glob('*.receipt'):
    digest=json.loads(receipt.read_bytes())['sha256']
    if hashlib.sha256(receipt.with_name(digest+'.json').read_bytes()).hexdigest()!=digest:
        raise ValueError('Corrupt ISS capture')
if not ids or not ids < set(after['snapshots']) or not list((run/'dumps').glob('*.dump')):
    raise ValueError('History or backup check failed')
with lake.session(read_only=True, initialize_if_missing=False) as con:
    status,issues,warnings=con.execute('select status,issues,warnings from lake.update_runs order by run_id desc limit 1').fetchone()
result=dict(before=max(ids),after=after['version'],retained=len(ids),pins=len(after['pins']),
            tables=len(after['tables']),qc=status,issues=issues,warnings=warnings,
            captures=len(list((run/'series').glob('*.receipt'))))
(run/'summary.json').write_text(json.dumps(result))
print(result)
if warnings or status not in ('ok','issues') or not result['captures']:
    raise SystemExit(1)
PY
