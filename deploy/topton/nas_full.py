"""One offline Windows MOEX data backup. Never prune old generations."""
import argparse
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime

sys.path.insert(0, str(Path.cwd()))
from moexutils import backup, lake
from deploy.topton.compare_lake import collect


class HashWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, block):
        self.digest.update(block)
        return self.stream.write(block)

    def tell(self):
        return self.stream.tell()


def checked_stat(path):
    info = path.lstat()
    # Windows junctions are mount-point reparse points, not symbolic links.
    if stat.S_ISLNK(info.st_mode) or (
        os.name == 'nt' and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
    ):
        raise ValueError(f'Unexpected link: {path}')
    return info


def walk_source(root):
    checked_stat(root)
    for folder, dirs, names in os.walk(root, topdown=True, onerror=fail, followlinks=False):
        folder = Path(folder)
        for name in dirs:
            checked_stat(folder / name)
        yield folder, names


def inventory(root):
    files = {}
    for folder, names in walk_source(root):
        for name in names:
            p = folder / name
            info = checked_stat(p)
            files[p.relative_to(root).as_posix()] = (info.st_size, info.st_mtime_ns)
    return files


def fail(error):
    raise error


def snapshot():
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        return con.execute("select max(snapshot_id) from ducklake_snapshots('lake')").fetchone()[0]


def create(destination):
    root = Path(lake.DATA_ROOT)
    if (root != Path('F:/moex-data') or lake.PG_DATABASE != 'moex_lake'
            or lake.PG_HOST not in ('localhost', '127.0.0.1') or os.getenv('MOEX_READ_REPLICA')
            or os.getenv('MOEX_LAKE_CATALOG')):
        raise ValueError('Expected production Windows profile')
    if not destination.is_absolute() or destination.resolve().is_relative_to(root.resolve()):
        raise ValueError('Specify an absolute backup path outside the source')
    write_generation(root, destination)


def write_generation(root, destination):
    name = datetime.now().strftime('full-%Y%m%d-%H%M%S')
    target = destination / (name + '.partial')
    target.mkdir(parents=True)
    print(target, flush=True)
    version = snapshot()
    before = inventory(root)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        control = 'reports/control-center'
        if (root / control).is_dir():
            shutil.copytree(root / control, Path(temp) / control)
            for key, stamp in before.items():
                if key.startswith(control + '/'):
                    st = (root / key).stat()
                    if stamp != (st.st_size, st.st_mtime_ns):
                        raise RuntimeError(f'Changed while staging: {key}')
                    staged = (Path(temp) / key).stat()
                    if staged.st_size != st.st_size:
                        raise RuntimeError(f'Truncated while staging: {key}')
                    before[key] = (staged.st_size, staged.st_mtime_ns)
        dump = Path(backup.backup_catalog(temp, keep=0))
        expected = Path(temp) / 'expected.json'
        expected.write_text(json.dumps(collect(version), sort_keys=True), encoding='utf8')
        (target / 'revision.txt').write_bytes(subprocess.check_output(['git', 'rev-parse', 'HEAD']))
        print(version, len(before), sum(x[0] for x in before.values()), flush=True)
        with (target / 'full.tar').open('xb', buffering=4 << 20) as stream:
            writer = HashWriter(stream)
            with tarfile.open(fileobj=writer, mode='w') as archive:
                archive.add(dump, 'catalog.dump')
                archive.add(expected, 'expected.json')
                for folder, _ in walk_source(root):
                    if folder != root:
                        archive.add(folder, 'data/' + folder.relative_to(root).as_posix(), recursive=False)
                for i, key in enumerate(sorted(before)):
                    p = (Path(temp) if key.startswith(control + '/') else root) / key
                    if not stat.S_ISREG(checked_stat(p).st_mode):
                        raise ValueError(f'Unexpected file type: {key}')
                    archive.add(p, 'data/' + key, recursive=False)
                    st = p.stat()
                    if before[key] != (st.st_size, st.st_mtime_ns):
                        raise RuntimeError(f'Changed during backup: {key}')
                    if i % 10000 == 0:
                        print(i, stream.tell(), flush=True)
            stream.flush()
            os.fsync(stream.fileno())
    after = inventory(root)
    for key in before.keys() | after.keys():
        if not key.startswith('reports/control-center/') and before.get(key) != after.get(key):
            raise RuntimeError(f'Changed during backup: {key}')
    if snapshot() != version:
        raise RuntimeError('Snapshot changed')
    print('Reading back NAS', flush=True)
    with (target / 'full.tar').open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != writer.digest.hexdigest():
        raise RuntimeError('NAS readback mismatch')
    (target / 'SHA256SUMS').write_bytes(f'{digest}  full.tar\n'.encode())
    print(target.rename(destination / name), digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    create(parser.parse_args().destination)
