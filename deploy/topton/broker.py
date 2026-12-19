"""Manual TOPTON read-only enrollment and isolated current portfolio collection."""
import getpass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import warnings

BASE = Path('/data/moex/transition')
PRIVATE = Path('/data/moex/ops/broker')
KEY = PRIVATE/'readonly.env'
HOST = 'invest-public-api.tbank.ru'


class Refused(Exception):
    pass


def allowed(accounts):
    # T-Invest AccessLevel: reject full and unknown rights, even on closed accounts.
    opened = set()
    for account in accounts:
        if int(account.access_level) not in (2, 3):
            raise Refused('Token is not strictly read-only')
        if int(account.status) == 2:
            if int(account.access_level) != 2 or not account.id:
                raise Refused('Open account not readable')
            opened.add(hashlib.sha256(account.id.encode()).hexdigest()[:12])
    if not opened:
        raise Refused('No readable open accounts')
    return opened


def rights(token):
    from tinkoff.invest import Client
    with Client(token, target=HOST) as client:
        return allowed(client.users.get_accounts().accounts)


def enroll():
    if KEY.exists() or KEY.is_symlink():
        raise Refused('Credential already installed')
    if not sys.stdin.isatty():
        raise Refused('Interactive SSH terminal required')
    warnings.simplefilter('error', getpass.GetPassWarning)
    token = getpass.getpass('T-Invest read-only token (hidden): ').strip()
    if not re.fullmatch(r'[A-Za-z0-9._=-]+', token):
        raise Refused('Invalid input')
    rights(token)
    with KEY.open('x', encoding='ascii') as f:
        f.write('TINVEST_TOKEN=' + token + '\n')
    print('READ_ONLY verified and saved')


def verify(out, script, expected):
    path, = (out/'portfolio').glob('*/broker.json')
    raw = path.read_bytes()
    manifest = json.loads(path.with_name('manifest.json').read_bytes())
    snapshot = json.loads(raw)
    rows = snapshot['accounts']
    if (manifest['broker_sha256'] != hashlib.sha256(raw).hexdigest()
            or manifest['source_script_sha256'] != hashlib.sha256(script.read_bytes()).hexdigest()
            or snapshot['errors'] or len(rows) != len(expected)
            or {r['key'] for r in rows} != expected
            or any(not r.get('portfolio') or not r.get('positions') for r in rows)):
        raise Refused('Incomplete or inconsistent broker snapshot')
    return manifest


def collect(src):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    if not KEY.is_file() or KEY.is_symlink() or KEY.stat().st_mode & 0o077 or KEY.stat().st_uid != os.getuid():
        raise Refused('Missing or unsafe read-only credential')
    from rlmoex.config import get_settings
    expected = rights(get_settings().require_token())
    scripts = src/'analytics/scripts'
    out = Path(tempfile.mkdtemp(dir=BASE, prefix='broker.'))
    env = dict(os.environ, PYTHONPATH=str(src/'sdk'), RL_DATA_ROOT=str(out))

    def run(script):
        return subprocess.check_output([sys.executable, script, '--rl-project', src/'rl'],
                                       timeout=900, stderr=subprocess.DEVNULL, env=env)

    gate = json.loads(run(scripts/'check_portfolio_trading_day.py'))
    if gate['date'] != str(datetime.now(ZoneInfo('Europe/Moscow')).date()):
        raise Refused('Calendar date mismatch')
    (out/'calendar.json').write_text(json.dumps(gate))
    if gate['allowed'] is not True:
        print('Calendar closed, no snapshot')
        return
    script = scripts/'collect_private_portfolio.py'
    run(script)
    manifest = verify(out, script, expected)
    (out/'verified.json').write_text(json.dumps(manifest))
    print('Verified read-only snapshot', out)


def main():
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    src = Path(sys.prefix).parent.resolve()
    if src.parent != BASE or not src.name.startswith('sources.'):
        raise Refused('Use the isolated broker-env')
    PRIVATE.mkdir(exist_ok=True, mode=0o700)
    if PRIVATE.resolve() != PRIVATE or PRIVATE.stat().st_mode & 0o077 or PRIVATE.stat().st_uid != os.getuid():
        raise Refused('Unsafe private directory')
    ca = Path.home()/'moex-trial/moex.pem'
    os.environ.clear()
    os.environ.update(PATH='/usr/bin:/bin', GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=str(ca),
                      RL_ENV_FILE=str(KEY), PYTHONDONTWRITEBYTECODE='1')
    sys.path[:0] = [str(src/'sdk'), str(src/'rl/src')]
    if sys.argv[1:] == ['enroll']:
        enroll()
    elif sys.argv[1:] == ['collect']:
        collect(src)
    elif sys.argv[1:] == ['check']:
        import grpc
        from tinkoff.invest import Client
        from rlmoex.config import env_file_path
        if not Client or env_file_path() != KEY:
            raise Refused('Invalid broker environment')
        with grpc.secure_channel(HOST+':443', grpc.ssl_channel_credentials(ca.read_bytes())) as channel:
            grpc.channel_ready_future(channel).result(timeout=15)
        print('gRPC ready, credential present:', KEY.exists())
    else:
        raise Refused('Expected check, enroll or collect')


if __name__ == '__main__':
    try:
        main()
    except Refused as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit('Broker check failed: ' + type(exc).__name__)
