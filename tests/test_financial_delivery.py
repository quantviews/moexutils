import importlib.util
import json
from pathlib import Path

import pytest

from moexutils.control_center import publish

spec = importlib.util.spec_from_file_location('delivery', Path(__file__).parents[1]/'scripts/publish_financial_control_center.py')
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)


def test_delivery_snapshots_one_checked_release(tmp_path):
    doc = {'source_id': 'financial_analytics', 'generated_at': '2026-12-09T10:00:00+00:00'}
    path = publish(doc, tmp_path)
    pointer, ref, raw = delivery.release(tmp_path)
    assert ref == path.name
    assert json.loads(pointer)['result_ref'] == ref
    assert json.loads(raw) == doc
    path.write_text('broken')
    with pytest.raises(ValueError, match='checksum'):
        delivery.release(tmp_path)


def test_delivery_rejects_traversal(tmp_path):
    (tmp_path/'latest.json').write_text(json.dumps({'result_ref': '../private.json'}))
    with pytest.raises(ValueError, match='Unsafe'):
        delivery.release(tmp_path)
