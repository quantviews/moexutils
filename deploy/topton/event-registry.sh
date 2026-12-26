#!/usr/bin/env bash
# The native shadow monitor builds the registry, sends once and verifies the SOYO acknowledgement.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/.." && pwd)
base=/data/moex
source "$base/ops/market-env.sh"
cd "$release"
export PATH="$base/transition/env/bin:$PATH"
export PYTHONPATH="$MARKET/finance/moexutils:$base/transition/release/finance/moex-analytics:$base/transition"
export POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PREFECT_API_URL="http://127.0.0.1:14201/api"
export PREFECT_HOME="$PWD/prefect" PREFECT_SERVER_ANALYTICS_ENABLED=false
export PGOPTIONS="-c default_transaction_read_only=on"
python -B -m strategy_registry.autonomous "$OPS" >&2
python -B -m strategy_registry.health >&2
python -B - <<'PY'
from datetime import datetime
from pathlib import Path
from strategy_registry import read
from strategy_registry.flow import MSK, select_run
from strategy_registry.autonomous import confirmed

day = datetime.now(MSK).date().isoformat()
archive = select_run(Path('state'), day).name
keys = {read(f)['catalogue'] for f in (Path('receipts')/day).glob('*.json')
        if read(f)['archive'] == archive}
key, = keys
ack = confirmed(Path('receipts')/day, archive, key)
if not ack or not ack['receipt']['cards']:
    raise RuntimeError('No matching SOYO receipt')
print(key)
PY
