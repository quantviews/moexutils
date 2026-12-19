import copy
import io
import tarfile

import pytest

from deploy.topton.native_private import verify
from deploy.topton.stage_native_sources import build
from deploy.topton import telegram_exit


def test_proxy_only_in_collector(monkeypatch):
    import os
    monkeypatch.setenv('no_proxy', '*')
    monkeypatch.setenv('https_proxy', 'other')
    monkeypatch.setenv('REQUESTS_CA_BUNDLE', 'moex.pem')
    env = telegram_exit.environment(12345)
    assert env['HTTPS_PROXY'] == env['HTTP_PROXY'] == 'http://127.0.0.1:12345'
    assert not {'no_proxy', 'https_proxy', 'REQUESTS_CA_BUNDLE'}.intersection(env)
    assert os.environ['https_proxy'] == 'other'


def test_exit_must_be_online_and_selected(monkeypatch):
    monkeypatch.setattr(telegram_exit, 'EXIT', None)
    with pytest.raises(RuntimeError, match='Missing Telegram'):
        telegram_exit.check_route({})
    monkeypatch.setattr(telegram_exit, 'EXIT', '192.0.2.1')
    monkeypatch.setattr(telegram_exit, 'NAME', 'test-exit')
    peer = dict(ID='abc', DNSName=telegram_exit.NAME+'.example.', Online=True,
                TailscaleIPs=[telegram_exit.EXIT], ExitNodeOption=True, ExitNode=True)
    status = dict(BackendState='Running', Peer={'node': peer},
                  ExitNodeStatus=dict(ID='abc', Online=True))
    telegram_exit.check_route(status)
    for change in (dict(Online=False), dict(ID='other'), dict(DNSName='other'),
                   dict(ExitNode=False), dict(TailscaleIPs=[])):
        with pytest.raises(RuntimeError):
            telegram_exit.check_route(dict(status, Peer={'node': peer | change}))
    with pytest.raises(RuntimeError):
        telegram_exit.check_route(dict(status, ExitNodeStatus=None))


@pytest.mark.parametrize('fault', ['gap', 'lost', 'empty', 'stale', None])
def test_refresh(fault):
    old = dict(active_channels=['a'], posts={'1': {}}, channels={'a': {'status': 'ok'}},
               checked_at='2026-12-11T00:00:00Z')
    new = copy.deepcopy(old)
    new['checked_at'] = '2026-12-12T00:00:00Z'
    new['posts']['2'] = {}
    if fault == 'lost':
        del new['posts']['1']
    elif fault == 'empty':
        new['active_channels'] = []
    elif fault == 'gap':
        new['channels']['a']['status'] = 'gap_requires_backfill'
    elif fault == 'stale':
        new['checked_at'] = old['checked_at']
    else:
        assert verify(old, new) == 1
        return
    with pytest.raises(ValueError):
        verify(old, new)


def test_source_allowlist(tmp_path):
    def write(name, data=''):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)

    for name in ['collect_telegram_channels', 'check_portfolio_trading_day', 'collect_private_portfolio']:
        write(f'moex-analytics/scripts/{name}.py')
    for name in ['__init__', 'config', 'live/__init__', 'live/tls']:
        write(f'RL/src/rlmoex/{name}.py')
    write('RL/.env', 'excluded')
    write('RL/.venv/Lib/site-packages/tinkoff_investments-0.2.0b117.dist-info/METADATA')
    write('RL/.venv/Lib/site-packages/tinkoff/example.py', 'included')
    write('scripts/control_center.py')
    write('registry/publications.csv', 'id,title,type,status,status_reviewed,target,target_submission,'
          'target_publication,target_manuscript,actual_submission,actual_publication,next_action,'
          'other\na,b,c,d,e,f,g,h,i,j,k,l,excluded')
    write('papers/data/a.json', '{"blockers":[],"milestone":"a","notes":"excluded"}')
    with tarfile.open(fileobj=io.BytesIO(build(tmp_path, tmp_path))) as archive:
        assert archive.extractfile('sdk/tinkoff/example.py').read() == b'included'
        for item in archive:
            assert item.mode == 0o600
            assert b'excluded' not in archive.extractfile(item).read()
