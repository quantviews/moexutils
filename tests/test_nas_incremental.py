from datetime import datetime, date
import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from deploy.topton import nas_incremental as job


@pytest.mark.parametrize('stamp,day', [
    ('2026-12-13 12:00', '2026-12-12'),
    ('2026-12-14 08:00', '2026-12-12'),
    ('2026-12-15 00:25', '2026-12-12'),
    ('2026-12-15 02:10', '2026-12-15'),
])
def test_expected_nightly(stamp, day):
    assert job.expected_date(datetime.fromisoformat(stamp)) == date.fromisoformat(day)


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    root = tmp_path / 'moex-data'
    control = root / job.CONTROL
    control.mkdir(parents=True)
    (control / 'watch.json').write_text('v1')
    (root/'quotes').write_text('bonds')
    monkeypatch.setattr(job, 'ROOT', root)
    monkeypatch.setattr(job.lake, 'DATA_ROOT', str(root))
    monkeypatch.setattr(job.lake, 'PG_HOST', 'localhost')
    monkeypatch.setattr(job.lake, 'PG_DATABASE', 'moex_lake')
    for key in ('MOEX_READ_REPLICA', 'MOEX_LAKE_CATALOG'):
        monkeypatch.delenv(key, raising=False)
    fake = MagicMock()
    fake.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = (
        datetime.now(), datetime.now(), 'issues')
    monkeypatch.setattr(job.lake, 'session', fake)
    monkeypatch.setattr(job, 'snapshot', lambda: 10)
    monkeypatch.setattr(job, 'collect', lambda version: {'version': version})

    def dump(folder, keep):
        p = Path(folder)/'db'
        p.write_text('dump')
        return p

    monkeypatch.setattr(job.backup, 'backup_catalog', dump)
    monkeypatch.setattr(job.subprocess, 'check_output', lambda *args: b'git')
    commands = []

    def restic(args, **kwargs):
        cmd = args[2]
        commands.append(cmd)
        output = ''
        if cmd == 'snapshots':
            output = json.dumps([{'id': 'checked'}] if 'tag' in commands else [])
        elif cmd == 'backup':
            (control/'watch.json').write_text('v2 changed')
            output = json.dumps(dict(snapshot_id='pending', total_files_processed=5,
                                     data_added=11, total_bytes_processed=50))
        return MagicMock(returncode=0, stdout=output)

    monkeypatch.setattr(job.subprocess, 'run', restic)
    return tmp_path, commands


def test_publish_after_check(simulated):
    home, commands = simulated
    job.run(home)
    assert commands == ['snapshots', 'backup', 'check', 'tag', 'snapshots']
    assert json.loads((home/'latest.json').read_text())['snapshot'] == 'checked'
    job.run(home)
    assert commands.count('backup') == 1


def test_changed_lake_remains_pending(simulated, monkeypatch):
    home, commands = simulated
    monkeypatch.setattr(job, 'snapshot', iter([10, 11]).__next__)
    with pytest.raises(RuntimeError, match='Source changed'):
        job.run(home)
    assert 'tag' not in commands
    assert not (home/'latest.json').exists()


@pytest.mark.parametrize('fault', ['read', 'change'])
def test_failed_recheck_preserves_verified_receipt(simulated, monkeypatch, fault):
    home, commands = simulated
    receipt = home / 'latest.json'
    receipt.write_bytes(b'{"snapshot":"previous"}')
    scan = os.scandir

    def recheck(path):
        if path == str(job.ROOT) and 'backup' in commands:
            if fault == 'read':
                raise PermissionError('unreadable source')
            (job.ROOT / 'quotes').write_text('changed data')
        return scan(path)

    monkeypatch.setattr(os, 'scandir', recheck)
    with pytest.raises(PermissionError if fault == 'read' else RuntimeError,
                       match='unreadable source' if fault == 'read' else 'Source changed'):
        job.run(home)
    assert commands == ['snapshots', 'backup']
    assert receipt.read_bytes() == b'{"snapshot":"previous"}'
