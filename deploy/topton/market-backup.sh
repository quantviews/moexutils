#!/usr/bin/env bash
# Prepare an encrypted snapshot, then replicate immutable objects to a dedicated NAS folder.
set -euo pipefail
source /data/moex/ops/market-env.sh
test ! -e "$OPS/../transition/pending-shadow.json" || { echo 'Previous shadow delivery unconfirmed' >&2; exit 1; }
# Opt-in for the shadow instance only. Keep the existing timer and retries.
if [[ ${1:-run} == run && -f "$OPS/enable-shadow-refresh" ]]; then
    if [[ -f "$OPS/enable-bond-recovery" ]]; then
        export PATH="/data/moex/transition/env/bin:$PATH" PYTHONPATH="$OPS:$PWD"
        export MOEX_AUTO_BOND=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=4
        exec python "$OPS/bond_recovery.py"
    fi
    if [[ -s "$OPS/bond-recovery.json" ]]; then
        python - "$OPS/bond-recovery.json" <<'PY'
import json, sys
if json.load(open(sys.argv[1]))['status'] != 'backup_verified':
    raise SystemExit('Inspect interrupted recovery before reverting to daily refresh')
PY
    fi
    bash "$OPS/refresh-shadow-market.sh" --daily
fi
exec 9>"$OPS/backup.lock"
flock -n 9
test ! -e "$OPS/refresh.pending" || { echo 'Shadow refresh incomplete' >&2; exit 1; }
export RESTIC_PASSWORD_FILE="$OPS/restic.key" RESTIC_CACHE_DIR="$OPS/cache"
export RCLONE_CONFIG="$OPS/nas.conf"
repo="$OPS/local-v1"
remote=nas:data/backup/moex-data/topton-v1
stage="$OPS/stage"
mkdir -p "$stage"
backup() { restic -r "$repo" "$@"; }
fingerprint() {
    find "$MARKET/data" "$MARKET/finance" -type f ! -path '*/__pycache__/*' -printf '%p\t%s\t%T@\0' | LC_ALL=C sort -z | sha256sum
}
version() { psql -XwAt -v ON_ERROR_STOP=1 -c 'SELECT max(snapshot_id) FROM ducklake_snapshot'; }
prepare() {
    test -s "$repo/config"
    if find "$MARKET/finance" "$MARKET/data" \( -type l -o -name '.env*' -o -iname '*pgpass*' -o -name '*.key' -o -name '*.pem' \) -print -quit | grep -q .; then
        echo 'Unexpected link or sensitive file in the source' >&2
        exit 1
    fi
    export PYTHONDONTWRITEBYTECODE=1
    before=$(fingerprint)
    v=$(version)
    pg_dump -w -Fc -f "$stage/catalog.dump.tmp" "$PGDATABASE"
    pg_restore -l "$stage/catalog.dump.tmp" > "$stage/toc.tmp"
    grep -q ' TABLE DATA ' "$stage/toc.tmp"
    mv "$stage/catalog.dump.tmp" "$stage/catalog.dump"
    python "$MARKET/compare_lake.py" "$stage/expected.json"
    backup backup --json --group-by host --tag "lake-$v" --exclude '__pycache__' \
        "$stage/catalog.dump" "$stage/expected.json" "$MARKET/finance" "$MARKET/data" > "$OPS/backup.ndjson"
    test "$v" = "$(version)" && test "$before" = "$(fingerprint)" || { echo 'Source changed' >&2; exit 1; }
    backup check
    python - "$OPS" "$v" "$before" <<'PY'
import json,sys,datetime,pathlib,hashlib
root = pathlib.Path(sys.argv[1])
summary = json.loads((root/'backup.ndjson').read_text().splitlines()[-1])
report = {"prepared_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "snapshot":summary["snapshot_id"], "version":int(sys.argv[2]),
          "files":summary["total_files_processed"], "bytes":summary["total_bytes_processed"],
          "added":summary["data_added"], "source":sys.argv[3]}
if json.loads((root/'stage/expected.json').read_text())['version']!=report['version']:
    raise RuntimeError('Catalog changed')
report['fingerprint']=hashlib.sha256((root/'stage/expected.json').read_bytes()).hexdigest()
if (root/'refresh.json').exists():
    refreshed=json.loads((root/'refresh.json').read_bytes())
    if refreshed['snapshot']!=report['version'] or refreshed['fingerprint']!=report['fingerprint']:
        raise RuntimeError('Backup does not match the reviewed market')
(root/'prepared.tmp').write_text(json.dumps(report))
(root/'prepared.tmp').replace(root/'prepared.json')
print(report)
PY
}
refresh() {
    if test -s "$OPS/prepared.json" && python - "$OPS/prepared.json" "$(version)" "$(fingerprint)" <<'PY'
import json,sys
with open(sys.argv[1]) as f:
    doc=json.load(f)
sys.exit(0 if str(doc['version'])==sys.argv[2] and doc.get('source')==sys.argv[3] else 1)
PY
    then
        echo 'No source changes'
    else
        prepare
    fi
}
publish() {
    python - "$OPS" "$(version)" "$(fingerprint)" <<'PY'
import json,sys,pathlib
root = pathlib.Path(sys.argv[1])
prepared = json.loads((root/'prepared.json').read_bytes())
if str(prepared['version']) != sys.argv[2] or prepared['source'] != sys.argv[3]:
    raise SystemExit('Prepared market backup is stale')
if (root/'refresh.json').exists():
    refresh = json.loads((root/'refresh.json').read_bytes())
    if refresh['snapshot'] != prepared['version'] or refresh['fingerprint'] != prepared.get('fingerprint'):
        raise SystemExit('Prepared backup does not match the final QC snapshot')
PY
    test -s "$RCLONE_CONFIG"
    test "$(stat -c '%a:%u' "$RCLONE_CONFIG")" = "600:$(id -u)"
    # Refuse a different repository or an unavailable share before writing.
    rclone cat "$remote/config" --retries 1 | cmp - "$repo/config"
    sid=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot"])' "$OPS/prepared.json")
    [[ "$sid" =~ ^[0-9a-f]{64}$ ]]
    # Only the accepted snapshot is published. Never mirror deletions.
    files=("$repo"/snapshots/"$sid"*)
    test "${#files[@]}" = 1
    test -f "${files[0]}"
    name=$(basename "${files[0]}")
    for part in keys data index; do
        rclone copy "$repo/$part" "$remote/$part" --immutable --size-only --transfers 3
    done
    rclone copyto "$repo/config" "$remote/config" --immutable --size-only
    rclone mkdir "$remote/locks"
    rclone copyto "${files[0]}" "$remote/snapshots/$name" --immutable --size-only
    restic -r "rclone:$remote" check
    restic -r "rclone:$remote" snapshots --json "$sid" > "$OPS/accepted.tmp"
    python - "$OPS" <<'PY'
import json,sys,datetime,pathlib
root=pathlib.Path(sys.argv[1])
doc=json.loads((root/'prepared.json').read_bytes())
entry,=json.loads((root/'accepted.tmp').read_bytes())
if not entry['id'].startswith(doc['snapshot']):
    raise ValueError('Snapshot missing on NAS')
doc['verified_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(root/'published.tmp').write_text(json.dumps(doc))
(root/'published.tmp').replace(root/'published.json')
print(doc)
PY
}
case "${1:-run}" in
    prepare) prepare ;;
    publish) publish ;;
    refresh) refresh ;;
    run) refresh; publish ;;
    *) exit 2 ;;
esac
