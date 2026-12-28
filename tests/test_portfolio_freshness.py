from datetime import datetime, timezone

import pytest

from deploy.topton.portfolio_freshness import assess


def test_stale_statement_does_not_change_live_date():
    check = datetime(2026, 12, 28, tzinfo=timezone.utc)
    live = dict(broker='tbank', as_of='2026-12-25T18:00:00+03:00')
    old = dict(broker='vtb', as_of='2026-11-14T23:59:59+03:00')
    ws = dict(positions=[live], statement_imports=[dict(old, account_key=k) for k in 'abc'])
    report = assess(ws, '2026-12-25', check)
    assert report['sources']['tbank']['matches_market_date']
    assert not report['all_sources_aligned']
    ws['statement_imports'] = [dict(live, broker='vtb', account_key=k) for k in 'ab']
    assert not assess(ws, '2026-12-25', check)['all_sources_aligned']
    ws['positions'][0]['as_of'] = '2026-12-30T12:00:00Z'
    with pytest.raises(ValueError):
        assess(ws, '2026-12-25', check)


@pytest.mark.parametrize('keys, expected', [
    (['a', 'b', 'c'], True),
    (['a', 'a', 'a'], False),
    (['a', 'b', ' a '], False),
    (['a', 'b', 'c', 'a'], False),
    (['a', 'b', '  '], False),
    (['a', 'b', None], False),
    (['a', 'b', 123], False),
])
def test_vtb_requires_three_distinct_account_keys(keys, expected):
    live = dict(broker='tbank', as_of='2026-12-25T18:00:00+03:00')
    rows = [dict(live, broker='vtb', account_key=k) for k in keys]
    workspace = dict(positions=[live], statement_imports=rows)
    checked = datetime(2026, 12, 28, tzinfo=timezone.utc)
    result = assess(workspace, '2026-12-25', checked)
    assert result['sources']['tbank']['matches_market_date']
    assert result['sources']['vtb']['matches_market_date'] is expected
    assert result['all_sources_aligned'] is expected
    assert result['vtb_statements'] == len(keys)
    assert 'account_key' not in str(result)


def test_missing_vtb_account_key_blocks_alignment():
    row = dict(as_of='2026-12-25T18:00:00+03:00', broker='vtb')
    workspace = dict(positions=[dict(row, broker='tbank')],
                     statement_imports=[dict(row, account_key='a'), dict(row, account_key='b'), row])
    result = assess(workspace, '2026-12-25', datetime(2026, 12, 28, tzinfo=timezone.utc))
    assert not result['all_sources_aligned']
