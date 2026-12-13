#!/usr/bin/env bash
# Provision a NEW private directory. No activation of production jobs.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
target=${1:?new directory below /data/moex}
bundle=$(realpath -e "${2:?trusted bundle}")
digest=${3:?trusted SHA-256 from the source}
[[ $target =~ ^/data/moex/transition(-[0-9A-Za-z]+)?$ && $digest =~ ^[0-9a-f]{64}$ ]]
findmnt -n --mountpoint /data --source /dev/mapper/ubuntu--vg-data >/dev/null
test "$(realpath -e /data/moex)" = /data/moex
test "$(sha256sum < "$bundle" | cut -d' ' -f1)" = "$digest"
mkdir "$target"
cd "$target"
python3 - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit('Python 3.12 required')
PY
python3 -m venv --without-pip env
cp "$here"/{requirements-linux.lock,shadow_chain.py,compare_shadow.py,run-shadow.sh,reader_export.py} .
"$HOME/moex-trial/runtime/bin/python" -m pip --python env install --only-binary=:all: -r requirements-linux.lock
env/bin/python - "$bundle" <<'PY'
import hashlib, json, pathlib, sys, tarfile
root = pathlib.Path('release')
root.mkdir()
with tarfile.open(sys.argv[1]) as archive:
    for m in archive:
        dest = root/m.name
        if not m.isfile() or not dest.resolve().is_relative_to(root.resolve()):
            raise ValueError('Unsafe archive entry')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            f.write(archive.extractfile(m).read())
expected = json.loads((root/'sources.json').read_bytes())
found = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in root.rglob('*') if p.is_file() and p != root/'sources.json'}
if not expected or expected != found:
    raise ValueError('Source inventory mismatch')
PY
env/bin/python -m pip install --no-deps --no-build-isolation \
    -e release/finance/moexutils -e release/finance/dividends -e release/finance/vectorbt \
    -e release/finance/futures-analytics -e release/finance/moex-analytics
env/bin/python -m pip check
mkdir release/finance/moexutils/logs
cp /data/moex/market/update.log release/finance/moexutils/logs/update.log
echo "Shadow bundle installed at $target. No schedules changed."
