import datetime as dt
import json

import pytest

from deploy.topton import mxi_shadow_record as rec


def test_native_proof_rejects_late_or_changed_input(tmp_path):
    p, m = tmp_path / 'pointer', tmp_path / 'manifest'
    p.write_text(json.dumps({'available_at': '2026-12-28T09:30:01+03:00'}))
    m.write_bytes(b'original')
    day = dt.date(2026, 12, 28)
    proof = dict(session_date=str(day), source='TOPTON ISS', checked_at='2026-12-28T06:40:00+00:00',
                 pointer_sha256=rec.digest(p), manifest_sha256=rec.digest(m))
    rec.proof_check(day, proof, p, m)
    for bad in [dict(session_date='2026-12-27'), dict(checked_at='2026-12-28T07:00:01+00:00'),
                dict(checked_at='2026-12-28T06:00:00+00:00'), dict(source='Windows')]:
        with pytest.raises(ValueError):
            rec.proof_check(day, proof | bad, p, m)
    m.write_bytes(b'changed')
    with pytest.raises(ValueError):
        rec.proof_check(day, proof, p, m)
