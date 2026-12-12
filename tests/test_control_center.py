import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from moexutils import control_center as cc


def test_recorded_decision_binds_frozen_files_not_current_delivery(tmp_path):
    inputs = tmp_path/'inputs'
    inputs.mkdir()
    files = {}
    for kind in ('calendar', 'positions', 'tradable'):
        source = inputs/kind
        source.write_bytes(kind.encode())
        digest = cc.sha(source)
        source.rename(inputs/(digest+'.parquet'))
        files[kind] = {'sha256': digest}
    path = tmp_path/'decisions/2026-12-11.json'
    path.parent.mkdir()
    path.write_text(json.dumps(dict(session_date=path.stem, input_pointer_sha256='a'*64,
        source_files=files, input_metadata=dict(files, available_at='2026-12-11T09:30:00+03:00'))))
    event = dict(decision=str(path), decision_sha256=cc.sha(path))
    assert cc.decision_version(tmp_path, event)['input_version'] == 'a'*64
    (inputs/(digest+'.parquet')).write_bytes(b'revision')
    with pytest.raises(ValueError, match='frozen'):
        cc.decision_version(tmp_path, event)
    path.write_text('{}')
    with pytest.raises(ValueError, match='decision'):
        cc.decision_version(tmp_path, event)


def test_log_incomplete_attempt_does_not_replace_success():
    text = ('===== start 08.12.2026 00:30:00\n [stock_stale] old\n'
            '===== exit 0 08.12.2026 00:40:00\n'
            '===== start 09.12.2026 00:30:00\n')
    attempt, success, findings = cc.log_runs(text)
    assert attempt['status'] == 'incomplete'
    assert success['finished_at'] == '2026-12-08T00:40:00+03:00'
    assert findings == []


def test_log_failed_quality_is_distinct_from_exit_code():
    attempt, success, findings = cc.log_runs(
        '===== start 09.12.2026 00:30:00\n [stock_stale] PIKK\n===== exit 0 09.12.2026 00:40:00\n')
    assert attempt == success
    assert findings == ['stock_stale']


def test_publish_is_immutable_and_preserves_pointer_on_corruption(tmp_path):
    doc = {'source_id': 'financial_analytics', 'generated_at': cc.now(), 'value': 1}
    first = cc.publish(doc, tmp_path)
    pointer = (tmp_path/'latest.json').read_bytes()
    assert cc.publish(doc, tmp_path) == first
    first.write_text('corruption')
    with pytest.raises(ValueError, match='checksum'):
        cc.publish(doc, tmp_path)
    assert (tmp_path/'latest.json').read_bytes() == pointer


def test_registry_read_never_executes_code(tmp_path):
    (tmp_path/'src').mkdir()
    (tmp_path/'src/registry.py').write_text(
        "raise Exception('must not execute')\nStrategySpec(name='one', status='accepted', frozen_params={'a': 1})")
    result = cc.vector_details(tmp_path)
    assert result['strategies'][0]['frozen_params'] == {'a': 1}
    assert result['revalidation_manifest'] is None


def test_strategy_cards_publish_only_registry_metadata(tmp_path):
    assert cc.strategy_cards(tmp_path) is None
    (tmp_path/'configs').mkdir()
    path = tmp_path/'configs/strategy-cards.json'
    card = dict(id='sample', status='watch', title='Research', variants={'path': 'private'})
    doc = dict(version=1, edition='2026-10-29', cards=[card])
    path.write_text(json.dumps(doc))
    assert cc.strategy_cards(tmp_path) == dict(edition=doc['edition'], cards=[
        dict(id='sample', status='watch', title='Research')])
    doc['cards'].append(card)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        cc.strategy_cards(tmp_path)


def test_unknown_inventory_ids_fail_before_collecting(tmp_path):
    (tmp_path/'projects.yaml').write_text('[]')
    (tmp_path/'datasets.yaml').write_text('[]')
    with pytest.raises(ValueError, match='Infrastructure'):
        cc.collect(*([tmp_path]*5), with_lake=False)


def test_portfolio_allowlist_excludes_private_values(tmp_path):
    folder = tmp_path/'workspace'
    folder.mkdir()
    (folder/'refresh-status.json').write_text(json.dumps({'state': 'complete', 'account': 'SECRET'}))
    (folder/'workspace.json').write_text(json.dumps({'as_of_min': '2026-11-14', 'positions': 'SECRET',
        'cash': 12345, 'market': {'snapshot_id': 35462, 'instruments': 'SECRET'}}))
    result = cc.portfolio_details(tmp_path)
    assert result['source_as_of_min'] == '2026-11-14'
    assert result['market_snapshot_id'] == 35462
    assert 'SECRET' not in json.dumps(result)
    assert '12345' not in json.dumps(result)


def test_schema_packaged_copy_matches_contract():
    root = Path(__file__).parents[1]
    assert (root/'contracts/financial-analytics.schema.json').read_bytes() == (
        root/'moexutils/financial-analytics.schema.json').read_bytes()


def test_prefect_gates_and_safe_commands(monkeypatch, tmp_path):
    pytest.importorskip('prefect')
    from moexutils import prefect_flows as flows
    run = Mock()
    monkeypatch.setattr(flows.subprocess, 'run', run)
    with pytest.raises(ValueError, match='disabled'):
        flows.existing_calculation.fn('moex-nightly', str(tmp_path), str(tmp_path), str(tmp_path/'log'))
    run.assert_not_called()
    assert '--send' not in flows.command('moex-portfolio-watch', tmp_path, tmp_path)[1]
    assert '--refresh-data' not in flows.command('vectorbt-revalidation', tmp_path, tmp_path)[1]
    with pytest.raises(ValueError, match='Unknown'):
        flows.command('arbitrary-command', tmp_path, tmp_path)


def test_migration_excludes_data_env_and_flags_literal_secret(tmp_path):
    spec = importlib.util.spec_from_file_location('migration', Path(__file__).parents[1]/'scripts/prepare_financial_migration.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'data').mkdir()
    (tmp_path/'data/private.json').write_text('{}')
    (tmp_path/'.env').write_text('password=private')
    (tmp_path/'main.py').write_text('token = "this-is-a-test-secret"')
    result = module.manifest(tmp_path)
    assert [r['path'] for r in result['files']] == ['main.py']
    assert result['files'][0]['review'] == 'possible_secret'
    assert not result['ready_to_push']
