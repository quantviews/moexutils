import json
import os
from pathlib import Path

import pytest

from deploy.topton import trial_backup as backup

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX symlinks')


@pytest.fixture
def case(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    logical, physical = base / 'logical', base / 'physical'
    mapping = dict(first='active', second='active', third='active', fourth='reference', fifth='proof')
    for name in set(mapping.values()):
        data = physical / name / 'data'
        (data / 'lake').mkdir(parents=True)
        (data / 'lake/a.parquet').write_bytes(b'abc')
        (logical / name).mkdir(parents=True)
        (logical / name / 'data').symlink_to(data, target_is_directory=True)

    def fake(*cmd):
        if cmd[0] == 'psql':
            return str(logical / mapping[cmd[cmd.index('-d')+1]] / 'data/lake') + '/|5'
        if cmd[0] == 'pg_dump':
            Path(cmd[cmd.index('-f')+1]).write_bytes(b'dump')
            return ''
        assert cmd[0] == 'pg_restore'
        if cmd[1] == '--file':
            assert cmd[2] == os.devnull
            return ''
        return '\n'.join(f'1; 0 42 TABLE DATA public ducklake_{table} owner'
                         for table in ('metadata','snapshot','table','data_file','delete_file'))

    monkeypatch.setattr(backup, 'check_socket', lambda: None)
    monkeypatch.setattr(backup, 'pg', fake)
    return dict(logical_base=logical, physical_base=physical, catalogs=mapping), base / 'output'


def test_shared_data_and_separate_catalogs(case):
    plan, out = case
    backup.stage(plan, out)
    doc = json.loads((out / 'manifest.json').read_bytes())
    assert len(doc['files']) == 3 and len(doc['dumps']) == 5
    assert doc['versions'] == dict.fromkeys(plan['catalogs'], 5)
    assert (out / 'active/data/lake/a.parquet').read_bytes() == b'abc'
    assert not (out / 'active/data').is_symlink()
    with pytest.raises(FileExistsError):
        backup.stage(plan, out)


@pytest.mark.parametrize('bad', ['outside', 'secret', 'missing', 'changed', 'wrong_root', 'empty_dump'])
def test_incomplete_is_never_ready(case, monkeypatch, bad):
    plan, out = case
    data = plan['physical_base'] / 'active/data'
    if bad == 'outside':
        (data / 'link').symlink_to(out.parent)
    elif bad == 'secret':
        (data / 'peer.pgpass').touch()
    elif bad == 'missing':
        plan['catalogs'].pop('first')
    elif bad == 'changed':
        ids = iter([5] * 5 + [6] * 5)
        monkeypatch.setattr(backup, 'version', lambda *_: next(ids))
    elif bad == 'wrong_root':
        plan['catalogs']['first'] = 'other'
        (plan['physical_base'] / 'other').symlink_to(data.parent)
        plan['catalogs']['fourth'] = 'other'
    else:
        pg = backup.pg
        monkeypatch.setattr(backup, 'pg', lambda *args: '' if args[0] == 'pg_restore' else pg(*args))
    with pytest.raises(ValueError):
        backup.stage(plan, out)
    assert not (out / 'manifest.json').exists()


@pytest.mark.parametrize('bad', ['service', 'multiple', 'port', 'tcp'])
def test_reject_ambiguous_connections(monkeypatch, bad):
    monkeypatch.setenv('PGHOST', '/private')
    monkeypatch.setenv('PGPORT', '5440')
    key, value = {'service': ('PGSERVICE', 'other'), 'multiple': ('PGHOST', '/private,localhost'),
                  'port': ('PGPORT', '5440,5441'), 'tcp': ('PGHOSTADDR', '::1')}[bad]
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        backup.check_socket()


@pytest.mark.parametrize('bad', ['link', 'dump', 'source', 'copy', 'unrelated', 'secret', 'extra', 'shape', 'nested'])
def test_recheck_before_manifest(case, monkeypatch, bad):
    plan, out = case
    root = plan['physical_base'] / 'active/data'
    if bad == 'shape':
        plan['catalogs']['second'] = 'reference'
    if bad == 'secret':
        (root / '.pgpass').touch()
    pg = backup.pg

    def change(*cmd):
        if bad == 'unrelated' and cmd[0] == 'pg_restore':
            return '1; 0 42 TABLE DATA public other owner'
        return pg(*cmd)

    monkeypatch.setattr(backup, 'pg', change)
    copy = backup.shutil.copytree

    def mutate(src, dst, *args, **kwargs):
        result = copy(src, dst, *args, **kwargs)
        if Path(src) == plan['physical_base'] / 'reference/data':
            if bad == 'link':
                link = plan['logical_base'] / 'active/data'
                link.rename(link.with_name('old'))
                link.symlink_to(plan['physical_base'] / 'proof/data')
            if bad == 'extra':
                (out / 'unlisted').touch()
            if bad == 'nested':
                (out / 'active/unlisted').touch()
            if bad == 'dump':
                (out / 'first.dump').write_bytes(b'changed')
            if bad == 'copy':
                (out / 'active/data/lake/a.parquet').write_bytes(b'changed')
            if bad == 'source':
                (root / 'lake/a.parquet').write_bytes(b'changed')
        return result

    monkeypatch.setattr(backup.shutil, 'copytree', mutate)
    with pytest.raises(ValueError):
        backup.stage(plan, out)
    assert not (out / 'manifest.json').exists()
