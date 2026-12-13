from copy import deepcopy
from pathlib import Path

from deploy.topton import paired_run
from deploy.topton.paired_compare import compare


def test_isolated_profile(monkeypatch):
    for key in ('MOEX_LAKE_CATALOG', 'PGPASSWORD', 'MOEX_READ_REPLICA', 'PYTHONPATH', 'TZ'):
        monkeypatch.setenv(key, 'production')
    env = paired_run.environment()
    assert env['MOEX_NO_NOTIFY'] == '1'
    assert env['PGDATABASE'] == env['MOEX_PG_DATABASE'] == 'moex_market'
    assert Path(env['MOEX_DATA_ROOT']) == paired_run.ROOT / 'data'
    assert env['PGPORT'] == env['MOEX_PG_PORT'] != '5432'
    assert not {'MOEX_READ_REPLICA', 'MOEX_LAKE_CATALOG', 'PYTHONPATH', 'PGPASSWORD'} & env.keys()
    assert env.get('TZ') == (None if paired_run.WIN else 'Europe/Moscow')


def test_compare_preserves_economic_differences():
    w = dict(version=2, snapshots=[1,2], duckdb='1', pins=[1], tables={'a':[3], 'b':[4]},
             market={'a':[9]})
    t = deepcopy(w)
    t['tables']['a'] = [5]
    wa = dict(pins={'1':[2,4]}, issues=1, warnings=0, status='issues', markets={},
              funding=[], seconds=12, findings=[['perpetual_parameter_changed','a','3 -> 4; observed=t1; end']])
    ta = deepcopy(wa)
    ta['findings'][0][2] = '3 -> 4; observed=t2; end'
    assert compare(w,t,wa,ta)['passed']
    ta['findings'][0][2] = '3 -> 5; observed=t2; end'
    assert not compare(w,t,wa,ta)['checks']['quality']
    t['tables']['b'] = [6]
    assert compare(w,t,wa,wa)['review'] == ['b']
    t['market']['a'] = [10]
    assert compare(w,t,wa,wa)['review'] == ['a','b']
