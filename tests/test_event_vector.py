import json
from datetime import datetime, timezone

import pytest

from deploy.topton.event_vector import digest, release


def test_verified_event(tmp_path):
    now = datetime.now(timezone.utc)
    assert release(12, now.date(), now, tmp_path) is None
    state = tmp_path / 'engine/state'
    receipts = state / 'receipts'
    receipts.mkdir(parents=True)
    key = 'a' * 64
    dest = state / key
    dest.mkdir()
    for name in ['daily.parquet', 'targets.json']:
        (dest / name).write_bytes(b'result')
    ids = list('abcdefgh')
    version = 'ducklake:12:sha256:' + 'b' * 64
    day = str(now.date())
    run = dict(archive=key, source=dict(snapshot=12, quotes=day), data_end=day,
               calculated_at=now.isoformat(), version=version, strategies=dict.fromkeys(ids),
               daily_sha256=digest(b'result'), targets_sha256=digest(b'result'))
    row = dict(input_version=version, observed_at=now.isoformat(), last_available_period=day,
               last_attempt=dict(started_at=now.isoformat(), finished_at=now.isoformat(), exit_code=0),
               details=dict(revalidation=run, orders_sent=False, strategies=[dict(name=i) for i in ids]))
    raw = json.dumps(row).encode()
    report = dest / 'vectorbt.json'
    report.write_bytes(raw)
    (receipts / f'{day}-12.json').write_text(json.dumps(dict(archive=key, sha256=digest(raw))))
    assert release(12, day, now, tmp_path)['details']['revalidation']['input_version'] == version
    with pytest.raises(ValueError):
        release(12, '1999-01-01', now, tmp_path)
    with pytest.raises(ValueError):
        release(12, day, now.replace(year=2000), tmp_path)
    for invalid in ['ducklake:12:sha256:abcd', 'ducklake:12:sha256:' + 'z' * 64]:
        row['input_version'] = run['version'] = invalid
        bad = json.dumps(row).encode()
        report.write_bytes(bad)
        path = receipts / f'{day}-12.json'
        path.write_text(json.dumps(dict(archive=key, sha256=digest(bad))))
        with pytest.raises(ValueError, match='Inconsistent'):
            release(12, day, now, tmp_path)
    report.write_bytes(raw)
    path.write_text(json.dumps(dict(archive=key, sha256=digest(raw))))
    (dest / 'targets.json').write_bytes(b'changed')
    with pytest.raises(ValueError, match='result checksum'):
        release(12, day, now, tmp_path)
    report.write_bytes(b'{}')
    with pytest.raises(ValueError, match='report checksum'):
        release(12, day, now, tmp_path)
