import hashlib
import json
import os
import tarfile
from pathlib import Path

import pytest

from deploy.topton import nas_full


@pytest.fixture
def offline(tmp_path, monkeypatch):
    root = tmp_path / 'source'
    root.mkdir()
    (root / 'raw').mkdir()
    (root / 'raw' / 'history').write_bytes(b'quotes')
    (root / 'empty').mkdir()
    destination = tmp_path / 'backup'

    def dump(folder, keep):
        assert keep == 0
        path = Path(folder) / 'test.dump'
        path.write_bytes(b'catalog')
        return path

    monkeypatch.setattr(nas_full.backup, 'backup_catalog', dump)
    monkeypatch.setattr(nas_full, 'snapshot', lambda: 25)
    monkeypatch.setattr(nas_full, 'collect', lambda n: {'version': n})
    monkeypatch.setattr(nas_full.subprocess, 'check_output', lambda *args: b'test')
    return root, destination


def test_full_generation(offline):
    root, destination = offline
    nas_full.write_generation(root, destination)
    generation, = destination.iterdir()
    assert not generation.name.endswith('.partial')
    archive = generation / 'full.tar'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == (generation/'SHA256SUMS').read_text().split()[0]
    with tarfile.open(archive) as tar:
        assert tar.extractfile('data/raw/history').read() == b'quotes'
        assert tar.getmember('data/empty').isdir()
        assert tar.extractfile('catalog.dump').read() == b'catalog'
        assert json.load(tar.extractfile('expected.json')) == {'version': 25}


def test_watch_updates_do_not_change_staged_report(offline, monkeypatch):
    root, destination = offline
    status = root / 'reports/control-center/watch-status.json'
    status.parent.mkdir(parents=True)
    status.write_bytes(b'old')

    def update(version):
        status.write_bytes(b'new status')
        return {'version': version}

    monkeypatch.setattr(nas_full, 'collect', update)
    nas_full.write_generation(root, destination)
    generation, = destination.iterdir()
    with tarfile.open(generation / 'full.tar') as tar:
        assert tar.extractfile('data/reports/control-center/watch-status.json').read() == b'old'
    assert status.read_bytes() == b'new status'


@pytest.mark.parametrize('fault', ['snapshot', 'readback', 'source'])
def test_no_publication_on_failure(offline, monkeypatch, fault):
    root, destination = offline
    if fault == 'snapshot':
        monkeypatch.setattr(nas_full, 'snapshot', iter([25, 26]).__next__)
    elif fault == 'source':
        def mutate(n):
            (root/'raw'/'history').write_bytes(b'changed source')
            return {}
        monkeypatch.setattr(nas_full, 'collect', mutate)
    else:
        monkeypatch.setattr(hashlib, 'file_digest', lambda *args: hashlib.sha256(b'bad'))
    with pytest.raises(RuntimeError):
        nas_full.write_generation(root, destination)
    generation, = destination.iterdir()
    assert generation.name.endswith('.partial')
    assert not (generation/'SHA256SUMS').exists()


def test_unreadable_directory_blocks_publication(offline, monkeypatch):
    root, destination = offline
    scan = os.scandir

    def deny_raw(path):
        if path == str(root / 'raw'):
            raise PermissionError('unreadable raw')
        return scan(path)

    monkeypatch.setattr(os, 'scandir', deny_raw)
    with pytest.raises(PermissionError, match='unreadable raw'):
        nas_full.write_generation(root, destination)
    generation, = destination.iterdir()
    assert generation.name.endswith('.partial')
    assert not (generation / 'SHA256SUMS').exists()


@pytest.mark.parametrize('target', ['raw', 'raw/history'])
def test_reject_links(offline, target):
    root, destination = offline
    try:
        (root / 'link').symlink_to(root / target, target_is_directory=(root / target).is_dir())
    except OSError as error:
        if getattr(error, 'winerror', None) == 1314:
            pytest.skip('Creating symlinks requires Windows developer mode or privilege')
        raise
    with pytest.raises(ValueError, match='Unexpected link'):
        nas_full.write_generation(root, destination)
    generation, = destination.iterdir()
    assert generation.name.endswith('.partial')


@pytest.mark.skipif(os.name != 'nt', reason='Windows junction')
def test_reject_junction(offline):
    import _winapi

    root, _ = offline
    _winapi.CreateJunction(str(root / 'raw'), str(root / 'junction'))
    with pytest.raises(ValueError, match='Unexpected link'):
        nas_full.inventory(root)
