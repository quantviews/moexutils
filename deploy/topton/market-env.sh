#!/usr/bin/env bash
# The active market instance and /data must both match the prepared layout.
set -euo pipefail
umask 077
export MARKET=/data/moex/market OPS=/data/moex/ops
export PATH="$OPS/tools/usr/bin:$HOME/moex-trial/runtime/bin:$HOME/moex-trial/pg/usr/lib/postgresql/17/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/moex-trial/pg/usr/lib/x86_64-linux-gnu"
export PGHOST="$MARKET/socket" PGPORT=55439 PGDATABASE=moex_market PGUSER="$(id -un)"
export PGPASSFILE="$MARKET/private.pgpass" TZ=Europe/Moscow MOEX_NO_NOTIFY=1
export MOEX_DATA_ROOT="$MARKET/data" MOEX_PG_BIN="$HOME/moex-trial/pg/usr/lib/postgresql/17/bin"
export MOEX_PG_HOST="$PGHOST" MOEX_PG_PORT="$PGPORT" MOEX_PG_DATABASE="$PGDATABASE" MOEX_PG_USER="$PGUSER"
export MOEX_BACKUP_DIR="$MARKET/dumps" REQUESTS_CA_BUNDLE="$HOME/moex-trial/moex.pem"
unset MOEX_LAKE_CATALOG MOEX_READ_REPLICA PGPASSWORD PGSERVICE PYTHONPATH
findmnt -n --mountpoint /data --source /dev/mapper/ubuntu--vg-data >/dev/null
test "$(realpath -e "$MARKET")" = "$MARKET"
test "$(realpath -e "$MOEX_DATA_ROOT/lake")" = "$MOEX_DATA_ROOT/lake"
test "$(psql -XwAt -c 'show data_directory')" = "$MARKET/cluster"
test "$(psql -XwAt -c "select value from ducklake_metadata where key='data_path'")" = "$MARKET/data/lake/"
cd "$MARKET/finance/moexutils"
