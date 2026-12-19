# Sourced only after native-market.sh validates the shadow path.
export PATH="$base/env/bin:$HOME/moex-trial/pg/usr/lib/postgresql/17/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$HOME/moex-trial/pg/usr/lib/x86_64-linux-gnu"
export PGHOST="$target/socket" PGPORT=55443 PGDATABASE=moex_market PGUSER="$(id -un)"
export PGPASSFILE="$target/peer.pgpass" TZ=Europe/Moscow MOEX_NO_NOTIFY=1
export MOEX_DATA_ROOT="$target/data" MOEX_PG_BIN="$HOME/moex-trial/pg/usr/lib/postgresql/17/bin"
export MOEX_PG_HOST="$PGHOST" MOEX_PG_PORT="$PGPORT" MOEX_PG_DATABASE="$PGDATABASE" MOEX_PG_USER="$PGUSER"
export REQUESTS_CA_BUNDLE="$HOME/moex-trial/moex.pem" PYTHONDONTWRITEBYTECODE=1
unset PGPASSWORD PGHOSTADDR PGSERVICE MOEX_LAKE_CATALOG MOEX_READ_REPLICA PYTHONPATH
