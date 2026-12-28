from datetime import datetime, timezone

import pytest

from deploy.topton.portfolio_freshness import assess


def test_stale_statement_does_not_change_live_date():
    check = datetime(2026, 12, 28, tzinfo=timezone.utc)
    live = dict(broker='tbank', as_of='2026-12-25T18:00:00+03:00')
    old = dict(broker='vtb', as_of='2026-11-14T23:59:59+03:00')
    ws = dict(positions=[live], statement_imports=[old] * 3)
    report = assess(ws, '2026-12-25', check)
    assert report['sources']['tbank']['matches_market_date']
    assert not report['all_sources_aligned']
    ws['statement_imports'] = [dict(live, broker='vtb')] * 2
    assert not assess(ws, '2026-12-25', check)['all_sources_aligned']
    ws['positions'][0]['as_of'] = '2026-12-30T12:00:00Z'
    with pytest.raises(ValueError):
        assess(ws, '2026-12-25', check)
