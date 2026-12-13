#!/usr/bin/env bash
# Bootstrap once. A failed proof leaves the Windows relay in charge.
set -euo pipefail
source /data/moex/ops/market-env.sh
if systemctl --user is-enabled --quiet moex-market-backup.timer; then
    echo 'Direct backup timer already enabled'
    exit 0
fi
if [[ ${1:-} == --wait ]]; then
    for i in {1..720}; do
        test ! -s "$OPS/nas.conf" || break
        sleep 10
    done
fi
test -s "$OPS/nas.conf"
export RCLONE_CONFIG="$OPS/nas.conf" RESTIC_PASSWORD_FILE="$OPS/restic.key"
remote=nas:data/backup/moex-data/topton-v1
test "$(stat -c '%a:%u' "$RCLONE_CONFIG")" = "600:$(id -u)"
rclone cat "$remote/config" --retries 1 | cmp - "$OPS/local-v1/config"
# A fresh dump exercises the write path even if the market is closed.
bash "$OPS/market-backup.sh" prepare
systemctl --user start moex-market-backup.service
exec 8>"$OPS/backup.lock"
flock -n 8
sid=$(python - "$OPS" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
prepared = json.loads((root / 'prepared.json').read_bytes())
published = json.loads((root / 'published.json').read_bytes())
if prepared['snapshot'] != published['snapshot']:
    raise RuntimeError('Published snapshot mismatch')
print(prepared['snapshot'])
PY
)
[[ "$sid" =~ ^[0-9a-f]{64}$ ]]
restic -r "rclone:$remote" check --read-data
bash "$OPS/market-restore.sh" nas "$sid"
systemctl --user enable --now moex-market-backup.timer
systemctl --user list-timers moex-market-backup.timer
