#!/usr/bin/env bash
# Manual, no deployment and no calls to the writer, trade recorder or live delivery.
set -euo pipefail
umask 077
source /data/moex/ops/market-env.sh
base=$(cd "$(dirname "$0")" && pwd -P)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=4
cd "$base/release"
exec 8>"$base/shadow.lock"
flock -n 8
case "${1:?market or validation}" in
  market) ;;
  validation)
    v=/data/moex/validation
    export PGHOST="$v/socket" PGPORT=55440 PGPASSFILE="$v/private.pgpass"
    export MOEX_DATA_ROOT="$v/data" MOEX_PG_HOST="$PGHOST" MOEX_PG_PORT="$PGPORT"
    test ! -f "$v/cluster/postmaster.pid"
    test "$(realpath -e "$v/cluster")" = "$v/cluster"
    pg_ctl -D "$v/cluster" -o "-c listen_addresses='' -c default_transaction_read_only=on" -l "$v/postgres.log" -w start
    trap 'pg_ctl -D "$v/cluster" -w stop' EXIT
    test "$(psql -XwAt -c 'show data_directory')" = "$v/cluster"
    test "$(psql -XwAt -c "select value from ducklake_metadata where key='data_path'")" = "$v/data/lake/"
    ;;
  *) exit 2 ;;
esac
"$base/env/bin/python" "$base/shadow_chain.py"
