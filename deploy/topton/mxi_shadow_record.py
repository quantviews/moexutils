"""Independent TOPTON shadow recorder. Never publishes or fabricates missed decisions."""
from datetime import datetime, time, timedelta
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
from zoneinfo import ZoneInfo

MSK = ZoneInfo('Europe/Moscow')
BASE = Path('/data/moex/transition')
ROOT = BASE / 'mxi-forward-shadow-v1'
DATA = Path('/data/moex/mxi-native')
JOURNAL = ROOT / 'outputs/mxi-forward-v1'


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def proof_check(day, proof, pointer, manifest):
    cutoff = datetime.combine(day, time(10), MSK)
    need(proof['session_date'] == str(day) and proof['source'] == 'TOPTON ISS'
         and proof['pointer_sha256'] == digest(pointer)
         and proof['manifest_sha256'] == digest(manifest), 'Wrong native receipt')
    checked = datetime.fromisoformat(proof['checked_at'])
    ready = datetime.fromisoformat(read(pointer)['available_at'])
    need(ready.astimezone(MSK).date() == day and ready <= checked <= cutoff, 'Late native input')


def verify(day):
    import mxi_morning as morning
    pins = read(JOURNAL / 'start.json')['hashes']
    need(len(pins) == 6 and all(digest(ROOT / k) == v for k, v in pins.items()), 'Frozen files changed')
    target = DATA / 'reports/mxi-forward-input'
    pointer = target / 'latest.json'
    cfg = read(ROOT / 'configs/mxi-forward-v1.json')
    need((ROOT / cfg['input']).resolve(strict=True) == pointer
         and (ROOT / cfg['output']).resolve(strict=True) == JOURNAL, 'Wrong shadow location')
    folder = DATA / 'observations/mxi-20261024/deliveries' / str(day)
    proof = read(target / 'verified' / f'{day}.json')
    proof_check(day, proof, pointer, folder / 'manifest.json')
    morning.verify(target, folder, day)
    return proof['pointer_sha256']


def main():
    os.umask(0o077)
    sys.path[:0] = [str(BASE / 'mxi'), str(BASE)]
    import mxi_morning as morning
    from session_shadow import decision_at
    now = datetime.now(MSK)
    day = now.date()
    need(ROOT.resolve() == ROOT and JOURNAL.resolve() == JOURNAL, 'Unsafe root')
    if not morning.x.FIRST <= day <= morning.x.LAST or day not in morning.x.calendar(day):
        print('No confirmed session')
        return
    pointer = verify(day)
    if sys.argv[1:] == ['--verify-only']:
        print('Verified native inputs and frozen code', day, pointer[:12])
        return
    cutoff = datetime.combine(day, time(10), MSK)
    need(sys.argv[1:] == ['--shadow'] and cutoff <= now < cutoff + timedelta(minutes=5),
         'No retrospective recording')
    path = JOURNAL / 'decisions' / f'{day}.json'
    if not path.exists():
        subprocess.run([sys.executable, '-B', 'scripts/record_mxi_forward.py'],
                       cwd=ROOT, timeout=100, check=True)
    audit = decision_at(DATA, JOURNAL, day)
    need(audit['pointer'] == pointer == verify(day)
         and datetime.fromisoformat(audit['recorded_at']) <= cutoff + timedelta(minutes=5),
         'Decision outside verified window')
    print(json.dumps(dict(shadow_only=True, **audit)))


if __name__ == '__main__':
    main()
