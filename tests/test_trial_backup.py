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
        assert cmd[0] == 'pg_restore' and cmd[1] == '-l'
        return ' TABLE DATA '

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
