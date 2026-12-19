"""One userspace Tailscale client for the public Telegram collector only."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time

STATE = Path('/data/moex/ops/telegram-ts')
EXIT = os.environ.get('MOEX_TELEGRAM_EXIT_IP')
NAME = os.environ.get('MOEX_TELEGRAM_EXIT_NAME')
CLI = ['/usr/bin/tailscale', f'--socket={STATE}/control.sock']

def require_exit():
    if not EXIT or not NAME:
        raise RuntimeError('Missing Telegram exit node configuration')



def check_route(status):
    require_exit()
    exit_node = status.get('ExitNodeStatus') or {}
    peers = [p for p in (status.get('Peer') or {}).values()
             if p.get('DNSName', '').split('.')[0] == NAME
             and EXIT in p.get('TailscaleIPs', []) and p.get('ExitNodeOption') and p.get('Online')]
    if (status['BackendState'] != 'Running' or len(peers) != 1
            or not peers[0].get('ExitNode') or not exit_node.get('Online')
            or not peers[0].get('ID') or peers[0]['ID'] != exit_node.get('ID')):
        raise RuntimeError('Required Telegram exit node unavailable')


def environment(port):
    env = {k: v for k, v in os.environ.items()
           if not k.lower().endswith('_proxy') and k not in ('REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE')}
    env['HTTPS_PROXY'] = env['HTTP_PROXY'] = f'http://127.0.0.1:{port}'
    return env


def listener(pid):
    # Only trust the loopback socket belonging to this specific daemon.
    fds = Path(f'/proc/{pid}/fd')
    sockets = set()
    for fd in fds.iterdir():
        try:
            sockets.add(str(fd.readlink()))
        except FileNotFoundError:
            continue
    ports = []
    for line in Path('/proc/net/tcp').read_text().splitlines()[1:]:
        cols = line.split()
        host, port = cols[1].split(':')
        if host == '0100007F' and cols[3] == '0A' and f'socket:[{cols[9]}]' in sockets:
            ports.append(int(port, 16))
    return ports[0] if len(ports) == 1 else None


def status():
    return json.loads(subprocess.check_output([*CLI, 'status', '--json'], timeout=8))


@contextmanager
def route():
    import fcntl

    require_exit()

    if STATE.resolve() != STATE or STATE.stat().st_mode & 0o077:
        raise RuntimeError('Unsafe Tailscale state directory')
    with (STATE/'collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STATE/'control.sock').exists():
            raise RuntimeError('Separate client already running or stale socket')
        with subprocess.Popen(['/usr/sbin/tailscaled', '--tun=userspace-networking',
                               f'--socket={STATE}/control.sock', f'--statedir={STATE}',
                               '--port=0', '--no-logs-no-support',
                               '--outbound-http-proxy-listen=127.0.0.1:0'],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as daemon:
            try:
                for _ in range(60):
                    if daemon.poll() is not None:
                        raise RuntimeError('Private Tailscale client stopped')
                    if (STATE/'control.sock').exists() and listener(daemon.pid):
                        state = status()['BackendState']
                        if state == 'Running':
                            break
                        if state in ('NeedsLogin', 'NeedsMachineAuth'):
                            raise RuntimeError('Telegram client needs enrollment')
                    time.sleep(0.5)
                else:
                    raise RuntimeError('Private Tailscale startup timed out')
                subprocess.run([*CLI, 'set', '--exit-node='+EXIT, '--exit-node-allow-lan-access=false',
                                '--accept-dns=false', '--accept-routes=false', '--shields-up'],
                               check=True, timeout=15)
                check_route(status())
                port = listener(daemon.pid)
                if not port:
                    raise RuntimeError('No private proxy')
                yield environment(port)
                check_route(status())
            finally:
                daemon.terminate()
                try:
                    daemon.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    daemon.kill()
