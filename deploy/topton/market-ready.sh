#!/usr/bin/env bash
set -eu
for i in {1..60}; do
    if "$HOME/moex-trial/pg/usr/lib/postgresql/17/bin/pg_isready" -q -h /data/moex/market/socket -p 55439 -d moex_market; then
        exit 0
    fi
    sleep 1
done
exit 1
