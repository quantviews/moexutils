"""Refresh an isolated dividend reserve. Never change the nightly review."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def reviewed(old, new):
    # A previous issuer approval binds the ticker, date and exact cash amount.
    allowed = sorted((r['ticker'], r['closing_date'], r['amount_rub']) for r in old['accepted'])
    found = sorted((r['ticker'], r['closing_date'], r['amount_rub']) for r in new)
    if found != allowed:
        raise ValueError('Dividend changes require issuer review')


def main():
    from shadow_dividends import build, read, sha
    os.umask(0o077)
    home = Path('/data/moex/transition/dividend-shadow-v1')
    root = home / 'dividend-reserve'
    finance = home.parents[1] / 'market/finance'
    args = [sys.executable, '-B', str(home / 'reserve_dividends.py'), str(root)]
    if sys.argv[1:] == ['--collect']:
        subprocess.run(args + ['--metadata', str(finance / 'moexutils/metadata')], check=True, timeout=3600)
    elif sys.argv[1:] != ['--verify']:
        raise SystemExit('Specify --collect or --verify')
    pointer = read(root / 'latest.json')
    subprocess.run(args + ['--verify'], check=True)
    old = read(root / 'review.json')
    if sha(root / old['run_id'] / 'manifest.json') != old['manifest_sha256']:
        raise ValueError('Damaged approval baseline')
    release = root / pointer['run_id']
    if read(root / 'latest.json') != pointer or sha(release / 'manifest.json') != pointer['manifest_sha256']:
        raise ValueError('Reserve changed')
    reviewed(old, read(release / 'additions.json'))
    baseline = read(root / old['run_id'] / 'audit.json')['rows']
    def conflicts(rows):
        return [r for r in rows if r['status'] in ('local_conflict', 'external_conflict')]
    if conflicts(baseline) != conflicts(read(release / 'audit.json')['rows']):
        raise ValueError('Conflict set changed, review required')
    run = Path(tempfile.mkdtemp(dir=home, prefix='verified-'))
    (run / pointer['run_id']).symlink_to(release, target_is_directory=True)
    (run / 'review.json').write_text(json.dumps(dict(old, **pointer), sort_keys=True))
    build(run, finance, run)
    print(run.name, len(read(run / 'dividend-input.json')['files']), 'shadow only')


if __name__ == '__main__':
    main()
