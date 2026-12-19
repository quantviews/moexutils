import os

import pytest

from deploy.topton import reader_export, relocate_queue


def link(path, target):
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize('name', ['run36163', 'pg36163', 'nas_20261213_132030'])
@pytest.mark.parametrize('wrong', [False, True])
def test_trial_volume(tmp_path, monkeypatch, name, wrong):
    base = tmp_path.resolve() / 'home'
    volume = tmp_path.resolve() / 'volume'
    folder = base / name
    folder.mkdir(parents=True)
    target = volume / ('unexpected' if wrong else name) / 'data'
    active = target / 'lake/main/item.parquet'
    active.parent.mkdir(parents=True)
    active.touch()
    link(folder / 'data', target)
    root = folder / 'data/lake'
    monkeypatch.setattr(relocate_queue, 'BASE', base)
    monkeypatch.setattr(reader_export, 'HOME', base)
    monkeypatch.setattr(reader_export, 'ROOT', root)
    for module in (reader_export, relocate_queue):
        monkeypatch.setattr(module, 'TRIAL_VOLUME', volume)
    queued = [relocate_queue.OLD + 'main/item.parquet']
    if wrong:
        with pytest.raises(ValueError, match='Unexpected root'):
            relocate_queue.validate_paths(root, queued, set())
    else:
        relocate_queue.validate_paths(root, queued, set())
        with pytest.raises(ValueError, match='active'):
            relocate_queue.validate_paths(root, queued, {active})
    if name == 'run36163' and not wrong:
        assert reader_export.physical_root() == target / 'lake'
    else:
        with pytest.raises(ValueError, match='Unexpected lake root'):
            reader_export.physical_root()
    assert active.exists()
