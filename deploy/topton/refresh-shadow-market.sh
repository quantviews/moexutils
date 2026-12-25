#!/usr/bin/env bash
# Shadow-only refresh. Never acquire the Windows writer role.
set -euo pipefail
source /data/moex/ops/market-env.sh
base=/data/moex/transition
test "$MARKET" = /data/moex/market
test "$MOEX_NO_NOTIFY" = 1
test ! -e "$MARKET/data/nightly-writer"
exec 8>"$base/direct.lock"
flock -n 8
exec 9>"$OPS/backup.lock"
flock -n 9
test ! -e "$base/pending-shadow.json"
period=
export PYTHONDONTWRITEBYTECODE=1 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=2
export PATH="$base/env/bin:$PATH"
if [[ ${1:-} == --recheck-bond ]]; then
    period=${2:?closed session required}
    run=$(cat "$OPS/refresh.pending")
    [[ "$run" =~ ^/data/moex/ops/refresh[.][a-zA-Z0-9]{8}$ && "$(realpath -e "$run")" == "$run" ]]
    test ! -e "$run/completed"
    test "$(tail -1 "$run/before")" = "$(python -c 'import json;print(json.load(open("/data/moex/ops/published.json"))["version"])')"
else
test ! -e "$OPS/refresh.pending"
if [[ ${1:-} == --daily ]]; then
    if [[ -s "$OPS/refresh.json" ]] && python - "$OPS/refresh.json" <<'PY'
from datetime import datetime
import json,sys
with open(sys.argv[1]) as f:
    stamp = datetime.fromisoformat(json.load(f)['verified_at'])
sys.exit(0 if stamp.astimezone().date() == datetime.now().date() else 1)
PY
    then
        echo 'Already refreshed today'
        exit 0
    fi
    # A persistent timer can wake up mid-session. Do not mix intraday bars with closes.
    [[ $(date +%H) < 09 ]] || { echo 'Outside overnight window' >&2; exit 1; }
fi
# Keep the normal loader and cursor. Only the shadow writer can isolate explicit access denial.
export MOEX_SHADOW_REFERENCE=1
run=$(mktemp -d "$OPS/refresh.XXXXXXXX")
echo "$run"
export MOEX_SERIES_CAPTURE="$run/series" MOEX_BACKUP_DIR="$run/dumps"
mkdir "$MOEX_BACKUP_DIR"
psql -XwAt -v ON_ERROR_STOP=1 -c 'select snapshot_id from ducklake_snapshot order by 1' > "$run/before"
python - "$run" <<'PY'
import json,sys
from pathlib import Path
run = Path(sys.argv[1])
previous = json.loads((run.parent/'published.json').read_bytes())
if int(previous['version']) != int((run/'before').read_text().splitlines()[-1]):
    raise SystemExit('Verify the prior backup before advancing the market')
PY
div_args=()
if [[ -d "$OPS/dividend-reserve" ]]; then
    python "$OPS/shadow_dividends.py" "$OPS/dividend-reserve" "$MARKET/finance" "$run"
    div_args=(--div-folder "$run/dividends")
fi
(set -C; echo "$run" > "$OPS/refresh.pending")
if timeout 2700 python -u update_data.py --no-maintenance "${div_args[@]}" > "$run/update.log" 2>&1; then
    :
else
    rc=$?
    if [[ $rc == 1 && ${MOEX_AUTO_BOND:-} == 1 ]]; then
        PYTHONPATH="$OPS:$PWD" python "$OPS/bond_recovery.py" capture "$run"
    fi
    exit "$rc"
fi
fi
python "$MARKET/compare_lake.py" "$run/actual.json"
python - "$run" "$period" <<'PY'
import hashlib,json,sys
from datetime import datetime, timezone
from pathlib import Path
from moexutils import lake
run = Path(sys.argv[1])
before = set(map(int,(run/'before').read_text().splitlines()))
actual = json.loads((run/'actual.json').read_bytes())
if not before < set(actual['snapshots']) or not list((run/'dumps').glob('*.dump')):
    raise SystemExit('History or dump missing')
for f in (run/'series').glob('*.receipt'):
    h = json.loads(f.read_bytes())['sha256']
    if hashlib.sha256(f.with_name(h+'.json').read_bytes()).hexdigest() != h:
        raise SystemExit('Invalid source capture')
with lake.session(read_only=True, initialize_if_missing=False) as con:
    status,issues,warnings = con.execute("select status,issues,warnings from lake.update_runs where mode='update' order by run_id desc limit 1").fetchone()
    dates = {t:str(con.execute(f'select max(date) from lake.{t}').fetchone()[0])
             for t in ('stocks_adjusted','bonds','futures','indexes')}
recovery = None
if sys.argv[2]:
    sys.path.append(str(run.parent))
    import os
    from recheck_bond import Unconfirmed, recheck

    def validate():
        if os.environ.get('MOEX_AUTO_BOND') == '1':
            from bond_recovery import guard, latest_run
            with lake.session(read_only=True, initialize_if_missing=False) as con:
                guard(run, actual, dates, latest_run(con))
                version = con.execute("select max(snapshot_id) from ducklake_snapshots('lake')").fetchone()[0]
                if version != actual['version']:
                    raise ValueError('Snapshot changed')

    validate()
    try:
        recovery = recheck(run, sys.argv[2], actual, dates, status, warnings)
        if os.environ.get('MOEX_AUTO_BOND') == '1':
            recovery['automatic'] = True
    except Unconfirmed as exc:
        validate()
        print(str(exc), file=sys.stderr)
        raise SystemExit(75)
    validate()
elif warnings or status not in ('ok','issues'):
    raise SystemExit('Nightly update failed')
if (len(set(dates.values())) != 1
        or dates['indexes'] >= str(datetime.now().date()) or len(actual['findings']) != issues):
    raise SystemExit('Incomplete market or failed update')
doc = dict(snapshot=actual['version'], periods=dates, status='issues' if recovery else status, issues=issues,
           verified_at=datetime.now(timezone.utc).isoformat(),
           fingerprint=hashlib.sha256((run/'actual.json').read_bytes()).hexdigest())
if ['refdata_stale', 'stock_refdata'] in actual['findings']:
    from moexutils import refdata
    doc['reference'] = refdata.restrictions(refdata._processed_until(), dates['indexes'])
if recovery:
    doc['recovery'] = recovery
if (run/'dividend-input.json').exists():
    dividends = json.loads((run/'dividend-input.json').read_bytes())
    doc['dividends'] = dict(version=dividends['run_id'], count=len(dividends['accepted']),
                            receipt=hashlib.sha256((run/'dividend-input.json').read_bytes()).hexdigest())
(run/'verified.json').write_text(json.dumps(doc))
(run/'latest.tmp').write_text(json.dumps(doc))
(run/'latest.tmp').replace(run.parent/'refresh.json')
(run.parent/'refresh.pending').rename(run/'completed')
print(doc)
PY
