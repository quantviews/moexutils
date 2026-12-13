"""Relay only encrypted restic objects from TOPTON using an existing Windows NAS session."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import uuid

SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=20', 'topton']
PREFIX = 'cd /data/moex/ops/local-v1 && '
OBJECT = re.compile(r'(?:config|(?:keys|snapshots|index)/[a-f0-9]{64}|data/[a-f0-9]{2}/[a-f0-9]{64})')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def manifest(text, sid):
    expected = {}
    for line in text.splitlines():
        digest, name = line.split('  ', 1)
        if not OBJECT.fullmatch(name) or not re.fullmatch('[a-f0-9]{64}', digest) or name in expected:
            raise ValueError('Unsafe repository object')
        if name.startswith('snapshots/') and name != 'snapshots/' + sid:
            continue
        expected[name] = digest
    if not {'config','snapshots/' + sid} <= expected.keys():
        raise ValueError('Missing prepared snapshot')
    return expected


def relay(root):
    doc = json.loads(subprocess.check_output(SSH + [PREFIX+'cat ../prepared.json']))
    sid = doc['snapshot']
    expected = manifest(subprocess.check_output(SSH + [PREFIX+
        'find config keys index data snapshots -type f -print0 | xargs -0 sha256sum'], text=True), sid)
    root.mkdir(exist_ok=True)
    (root/'locks').mkdir(exist_ok=True)
    # Publish snapshot last. Never replace existing repository objects.
    needed = []
    for name in sorted(expected, key=lambda x: (x.startswith('snapshots/'), x)):
        target = root / name
        if target.exists():
            if sha(target) != expected[name]:
                raise ValueError('Different NAS content: '+name)
        else:
            needed.append(name)
    print('Objects to transfer:',len(needed),flush=True)
    for start in range(0, len(needed), 100):
        batch = needed[start:start+100]
        with subprocess.Popen(SSH+[PREFIX+'tar -cf - -- '+' '.join(batch)],stdout=subprocess.PIPE) as p:
            with tarfile.open(fileobj=p.stdout, mode='r|', bufsize=1024*1024) as archive:
                for i, name in enumerate(batch):
                    member = archive.next()
                    if not member or not member.isfile() or member.name != name:
                        raise ValueError('Unexpected archive entry')
                    target = root/name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    tmp = root.parent/('topton-part-'+uuid.uuid4().hex)
                    with archive.extractfile(member) as src, tmp.open('xb') as dest:
                        while block := src.read(1048576):
                            dest.write(block)
                    if sha(tmp) != expected[name]:
                        raise ValueError('NAS readback mismatch')
                    tmp.rename(target)
                    if i%20 == 0:
                        print('Read back',start+i+1,flush=True)
                if archive.next() is not None:
                    raise ValueError('Unexpected trailing files')
            p.stdout.read()
            if p.wait():
                raise RuntimeError('SSH transfer failed')
    print('Verified',sid,len(expected))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    relay(parser.parse_args().destination)
