from copy import deepcopy
from datetime import date, datetime
import json

import duckdb
import pytest

from deploy.topton import financial_pair as pair


DAY = date(2026, 12, 14)
THROUGH = date(2026, 12, 11)
NOW = datetime(2026, 12, 14, 17, tzinfo=pair.MSK)


def fixture(name):
    period = DAY if name == 'futures-analytics' else THROUGH
    evidence = dict(last_positions=str(THROUGH), available_at='2026-12-14T09:30:00+03:00',
                    recorded_at='2026-12-14T10:01:00+03:00', oldest='2026-12-11T19:00:00+03:00',
                    newest='2026-12-11T19:00:00+03:00', qc={'checked_at': '2026-12-12T01:00:00+03:00', 'status': 'ok'},
                    calculated='2026-12-13T13:00:00Z',
                    datasets=[dict(table=t, last=str(THROUGH)) for t in pair.TABLES])
    if name == 'research-program-2027':
        evidence['newest'] = str(THROUGH)
    return dict(period=str(period), evidence=evidence, version='1', problems=[])


@pytest.mark.parametrize('name', pair.PROJECTS)
def test_independent_lag(name):
    item = fixture(name)
    assert pair.freshness(name, item, DAY, THROUGH, NOW)[0] == 'fresh'
    item['period'] = '2026-10-01'
    if name == 'futures-analytics':
        item['evidence'].update(available_at='2026-10-01T09:30:00+03:00', recorded_at='2026-10-01T10:00:00+03:00')
    if name == 'moex-analytics':
        item['evidence']['oldest'] = '2026-10-01T10:00:00Z'
    assert pair.freshness(name, item, DAY, THROUGH, NOW)[0] == 'stale'
    item['version'] = None
    assert pair.freshness(name, item, DAY, THROUGH, NOW)[0] == 'unknown'


def test_one_dataset_and_late_mxi():
    item = fixture('moex-data')
    item['evidence']['datasets'][2]['last'] = '2026-12-10'
    assert pair.freshness('moex-data', item, DAY, THROUGH, NOW) == ('stale', ['stale:shares'])
    item = fixture('futures-analytics')
    item['evidence']['available_at'] = '2026-12-14T07:00:01Z'
    assert pair.freshness('futures-analytics', item, DAY, THROUGH, NOW)[0] == 'invalid'


def test_stale_statement_even_without_positions():
    item = fixture('moex-analytics')
    brokers = pair.portfolio_dates(dict(
        positions=[dict(broker='tbank', as_of='2026-12-11T22:00:00Z', account='hidden')],
        statement_imports=[dict(broker='vtb', as_of='2026-11-14T23:59:59+03:00', file='hidden')]))
    assert brokers['tbank']['newest'] == '2026-12-12'
    assert brokers['vtb']['statement'] and 'hidden' not in str(brokers)
    item['evidence']['brokers'] = brokers
    assert pair.freshness('moex-analytics', item, DAY, THROUGH, NOW) == ('stale', ['stale:vtb'])


def test_same_id_changed_rows_and_different_id_same_content():
    table = dict(periods={'2026-12': [2, 'key', 'values']}, duplicates=0, null_keys=0, keys=['date'], schema='v1')
    a = dict(through=str(THROUGH), duckdb='1', delivery=dict(received=NOW.isoformat(),
             generated=NOW.isoformat(), verified=True), tables={n: deepcopy(table) for n in pair.TABLES},
             components={n: fixture(n) for n in pair.PROJECTS})
    b = deepcopy(a)
    b['components']['moex-data']['version'] = '2'
    assert not pair.compare(a, b, DAY, THROUGH, NOW)['components']['moex-data']['differences']
    b['components']['moex-data']['version'] = '1'
    b['tables']['shares']['periods']['2026-12'][2] = 'changed'
    b['delivery']['generated'] = '2026-12-14T13:00:00+03:00'
    result = pair.compare(a, b, DAY, THROUGH, NOW)
    assert result['lake_differences'] == {'shares': ['2026-12:values']}
    assert not result['topton']['delivery']['current']
    assert 'market_content' in result['components']['moex-data']['differences']
    b['tables']['shares']['periods']['2026-12'][1] = 'new key'
    assert pair.differences(a['tables'], b['tables'])['shares'] == ['2026-12:keys']
    b['through'] = str(DAY)
    with pytest.raises(ValueError):
        pair.compare(a, b, DAY, THROUGH, NOW)


def test_ducklake_key_hash_and_cutoff():
    class Reader:
        def execute(self, query, params=None):
            return con.execute(query.replace(' AT (VERSION => 5)', ''), params)

    def stats():
        return pair.keyed(Reader(), 'prices', ['date', 'symbol'], 5, THROUGH)

    with duckdb.connect() as con:
        con.execute('create schema lake')
        con.execute("create table lake.prices as select * from (values (date '2026-12-11','A',1), "
                    "(date '2026-12-11','B',2),(date '2026-12-12','C',3)) t(date,symbol,price)")
        old = stats()
        assert old['rows'] == 2
        con.execute('update lake.prices set price=3-price')
        new = stats()
        assert old['periods']['2026-12'][1] == new['periods']['2026-12'][1]
        assert old['periods']['2026-12'][2] != new['periods']['2026-12'][2]
        con.execute("update lake.prices set symbol='A'")
        assert stats()['duplicates'] == 1


def test_reuse_and_tamper(tmp_path):
    doc = {'session': str(DAY)}
    path = pair.save_report(doc, tmp_path)
    assert pair.save_report(doc, tmp_path) == path
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_bytes()) == doc
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        pair.save_report(doc, tmp_path)
