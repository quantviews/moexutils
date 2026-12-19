import json
import subprocess

import pytest

from deploy.topton import release


@pytest.mark.parametrize('name', [
    '../x.py', '/etc/x.py', 'moexutils/../x.py', 'deploy/topton/private.env',
    'moexutils/.env', 'data/raw.csv', 'metadata/personal.key', 'logs/run.py',
    'moexutils/sub/module.py', 'deploy/topton/extra/data.py', 'deploy/topton\\x.py',
])
def test_reject_unexpected_member(name):
    assert not release.allowed(name)


def test_release_is_repeatable_and_never_repairs_in_place(tmp_path):
    path = tmp_path.resolve() / 'staging'
    files = {'moexutils/lake.py': b'pass\n', 'deploy/topton/check.sh': b'true\n'}
    revision = 'a' * 40
    target = release.install(path, revision, files)
    assert json.loads((target/'manifest.json').read_bytes()) == release.manifest(revision, files)
    assert release.install(path, revision, files) == target
    with pytest.raises(ValueError, match='Conflicting'):
        release.install(path, revision, {**files, 'update_data.py': b'pass'})
    source = target/'moexutils/lake.py'
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='mismatch'):
        release.install(path, revision, files)
    assert source.read_bytes() == b'changed'


def test_git_objects_keep_lf_with_windows_checkout_filters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(['git', *args])

    git('init', '-q')
    git('config', 'core.autocrlf', 'true')
    git('config', 'core.safecrlf', 'false')
    for name in ('moexutils/lake.py', 'deploy/topton/direct_shadow.py',
                 'update_data.py', 'metadata/private.key'):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'pass\r\n')
    git('add', '.')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
        'commit', '-qm', 'fixture')
    revision = git('rev-parse', 'HEAD').decode().strip()
    git('update-ref', 'refs/remotes/origin/main', revision)
    files = release.build(revision)
    assert len(files) == 3 and set(files.values()) == {b'pass\n'}
    with pytest.raises(ValueError):
        release.build('HEAD')
