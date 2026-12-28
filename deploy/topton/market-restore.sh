#!/usr/bin/env bash
# Run only against a fresh directory. Do not start the production cluster.
set -euo pipefail
umask 077
ops=/data/moex/ops
export PATH="$ops/tools/usr/bin:$HOME/moex-trial/runtime/bin:$HOME/moex-trial/pg/usr/lib/postgresql/17/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/moex-trial/pg/usr/lib/x86_64-linux-gnu"
export RESTIC_PASSWORD_FILE="$ops/restic.key" RCLONE_CONFIG="$ops/nas.conf" TZ=Europe/Moscow
findmnt -n --mountpoint /data --source /dev/mapper/ubuntu--vg-data >/dev/null
case "$1" in
    local) repo="$ops/local-v1" ;;
    nas) repo=rclone:nas:data/backup/moex-data/topton-v1 ;;
    *) exit 2 ;;
esac
id="$2"
[[ "$id" =~ ^[a-f0-9]{64}$ ]]
if [[ $# -eq 3 ]]; then
    [[ "$1" == nas && "$3" =~ ^[a-f0-9]{64}$ ]]
    exec 8>/data/moex/transition/direct.lock
    flock -n 8
    exec 9>"$ops/backup.lock"
    flock -n 9
    test ! -e "$ops/refresh.pending"
    test ! -e /data/moex/transition/pending-shadow.json
    test ! -e /data/moex/market/data/nightly-writer
fi
target=$(mktemp -d /data/moex/proof.XXXXXXXX)
echo "Isolated proof $target"
restic -r "$repo" restore "$id" --target "$target" --verify
export PGHOST="$target/socket" PGPORT=55442 PGDATABASE=proof PGUSER="$(id -un)"
export PGPASSFILE="$target/peer.pgpass" MOEX_DATA_ROOT="$target/data/moex/market/data"
export MOEX_PG_HOST="$PGHOST" MOEX_PG_PORT="$PGPORT" MOEX_PG_DATABASE="$PGDATABASE" MOEX_PG_USER="$PGUSER"
unset PGPASSWORD PGHOSTADDR PGSERVICE MOEX_LAKE_CATALOG MOEX_READ_REPLICA PYTHONPATH
mkdir "$PGHOST"
printf '%s:55442:proof:%s:peer-only\n' "$PGHOST" "$PGUSER" > "$PGPASSFILE"
initdb --locale=C.UTF-8 -D "$target/pg" --auth-local=peer --auth-host=reject >/dev/null
printf "listen_addresses=''\nport=55442\nunix_socket_directories='%s'\nunix_socket_permissions=0700\n" "$PGHOST" >> "$target/pg/postgresql.conf"
pg_ctl -D "$target/pg" -l "$target/postgres.log" -w start
trap 'pg_ctl -D "$target/pg" -w stop' EXIT
createdb --maintenance-db=postgres proof
stage="$target/data/moex/ops/stage"
pg_restore --exit-on-error --no-owner --no-acl --single-transaction -d proof "$stage/catalog.dump"
psql -Xw -v ON_ERROR_STOP=1 -v root="$MOEX_DATA_ROOT/lake/" <<'SQL'
BEGIN;
UPDATE ducklake_metadata SET value=:'root'
WHERE key='data_path' AND value='/data/moex/market/data/lake/';
SELECT 1 / ((count(*)=1)::int) FROM ducklake_metadata WHERE key='data_path' AND value=:'root';
UPDATE ducklake_files_scheduled_for_deletion
 SET path=:'root'||substr(path,length('/data/moex/market/data/lake/')+1)
 WHERE NOT path_is_relative AND starts_with(path,'/data/moex/market/data/lake/');
SELECT 1 / ((count(*)=0)::int) FROM ducklake_files_scheduled_for_deletion
 WHERE NOT path_is_relative AND NOT starts_with(path,:'root');
COMMIT;
SQL
cd "$target/data/moex/market/finance/moexutils"
python /data/moex/market/compare_lake.py "$target/actual.json"
cmp "$target/actual.json" "$stage/expected.json"
if [[ $# -eq 3 ]]; then
    [[ "$3" =~ ^[a-f0-9]{64}$ ]]
    test "$(sha256sum "$target/actual.json" | cut -d' ' -f1)" = "$3"
fi
echo "Verified $id"
