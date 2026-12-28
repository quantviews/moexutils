#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
source /data/moex/ops/market-env.sh
export PYTHONPATH="$MARKET/finance/moexutils"
export PGOPTIONS="-c default_transaction_read_only=on" PYTHONDONTWRITEBYTECODE=1
exec /data/moex/transition/env/bin/python -B "$here/market_events.py" "$@"
