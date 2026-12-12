"""Prepare a private trial environment without sudo or system trust changes."""
import hashlib
import json
from pathlib import Path
import ssl
import subprocess
import sys
import urllib.request
import venv

ROOT_SHA256 = 'd26d2d0231b7c39f92cc738512ba54103519e4405d68b5bd703e9788ca8ecf31'


def fetch(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def main():
    home = Path.home()/'moex-trial'
    home.mkdir(mode=0o700, exist_ok=True)
    root = ssl.PEM_cert_to_DER_cert(sys.stdin.read().strip())
    if hashlib.sha256(root).hexdigest() != ROOT_SHA256:
        raise ValueError('Unexpected public root')
    ca = home/'moex.pem'
    ca.write_bytes(Path('/etc/ssl/certs/ca-certificates.crt').read_bytes() +
                   b'\n' + ssl.DER_cert_to_PEM_cert(root).encode())
    with urllib.request.urlopen('https://iss.moex.com/iss/engines.json',
                                context=ssl.create_default_context(cafile=str(ca)), timeout=20) as r:
        print('ISS', r.status, flush=True)
    runtime = home/'runtime'
    venv.create(runtime, with_pip=False)
    exe = runtime/'bin/python'
    # Ubuntu minimal may lack ensurepip. Use the universal wheel over verified TLS.
    meta = json.loads(fetch('https://pypi.org/pypi/pip/25.3/json'))
    item = next(i for i in meta['urls'] if i['filename'] == 'pip-25.3-py3-none-any.whl')
    raw = fetch(item['url'])
    if hashlib.sha256(raw).hexdigest() != item['digests']['sha256']:
        raise ValueError('Unexpected pip wheel checksum')
    wheel = home/item['filename']
    wheel.write_bytes(raw)
    subprocess.run([exe, '-c', 'import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module("pip",run_name="__main__")',
                    wheel, 'install', '-q', '--disable-pip-version-check',
                    '--only-binary=:all:', str(wheel), '-r', Path(__file__).with_name('requirements.lock')], check=True)
    subprocess.run([exe, '-m', 'pip', 'check'], check=True)
    with (home/'installed.lock').open('w') as out:
        subprocess.run([exe, '-m', 'pip', 'freeze'], stdout=out, check=True)


if __name__ == '__main__':
    main()
