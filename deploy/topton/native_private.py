"""One-off collection in an unpublished directory. No broker connection or delivery."""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .private_cycle import FILES, ROOT, folder, read, save, validate
    from .telegram_exit import NAME, route
else:
    from private_cycle import FILES, ROOT, folder, read, save, validate
    from telegram_exit import NAME, route

BASE = Path('/data/moex/transition')


def verify(old, new):
    names = old['active_channels']
    if (not names or names != new['active_channels']
            or any(new['channels'][name]['status'] != 'ok' for name in names)
            or not old['posts'].keys() <= new['posts'].keys()
            or datetime.fromisoformat(new['checked_at']) <= datetime.fromisoformat(old['checked_at'])):
        raise ValueError('Incomplete Telegram refresh')
    return len(new['posts']) - len(old['posts'])


def main():
    os.umask(0o077)
    src = Path(sys.argv[1]).resolve(strict=True)
    if src.parent != BASE or not src.name.startswith('sources.'):
        raise ValueError('Unexpected collector location')
    seed = folder(read(ROOT/'latest.json')['version'])
    out = Path(tempfile.mkdtemp(dir=BASE, prefix='collection.'))
    print(out, flush=True)
    for name in FILES:
        (out/name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(seed/name, out/name)
    registry = json.loads(subprocess.check_output(
        [sys.executable, src/'research/scripts/control_center.py'], timeout=30))
    if registry != read(seed/FILES[4]):
        raise ValueError('Registry changed, review before use')
    save(out/FILES[4], registry)
    old = read(seed/FILES[3])
    config = out/'portfolio/collector.json'
    save(config, {'telegram': dict(enabled=True, archive='research/telegram.json',
                                   channels=old['active_channels'])})
    with route() as env, (out/'channels.log').open('xb') as log:
        subprocess.run([sys.executable, src/'analytics/scripts/collect_telegram_channels.py', config],
                       stdout=log, stderr=subprocess.STDOUT, timeout=900, check=True,
                       env=env)
    added = verify(old, read(out/FILES[3]))
    validate([(out/name).read_bytes() for name in FILES])
    from moexutils.finance_trials import run_job
    os.environ['MOEX_PORTFOLIO_ROOT'] = str(out/'portfolio')
    run_job('portfolio-preview', BASE/'release/finance', Path('/data/moex/market/data'), out/'preview')
    summary = dict(source=seed.name, publications=len(registry['publications']),
                   channels=len(old['active_channels']), added=added, broker='unchanged', telegram_exit=NAME,
                   sha256={f: hashlib.sha256((out/f).read_bytes()).hexdigest() for f in FILES})
    save(out/'summary.json', summary)
    print({k: v for k, v in summary.items() if k not in ('sha256', 'source')})


if __name__ == '__main__':
    main()
