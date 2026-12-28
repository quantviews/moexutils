from datetime import datetime, timezone

import pytest

from deploy.topton import forward_shadow, reserve_shadow


@pytest.mark.parametrize('hour, minute, second, allowed', [
    (6, 59, 59, False), (7, 0, 0, True), (7, 5, 0, True), (7, 5, 1, False),
])
def test_forward_moscow_gate(hour, minute, second, allowed):
    assert forward_shadow.window(datetime(2026, 12, 28, hour, minute, second, tzinfo=timezone.utc)) is allowed


def test_reject_date_override(monkeypatch):
    monkeypatch.setattr('sys.argv', ['forward_shadow.py', '2026-12-24'])
    with pytest.raises(SystemExit, match='No date'):
        forward_shadow.main()


def test_approval_scope():
    item = dict(ticker='TEST', closing_date='2026-12-22', amount_rub='10')
    old = dict(accepted=[item])
    reserve_shadow.reviewed(old, [dict(item, status='new')])
    for changed in [[], [item, item], [dict(item, amount_rub='11')], [dict(item, ticker='OTHER')]]:
        with pytest.raises(ValueError):
            reserve_shadow.reviewed(old, changed)


def test_portfolio_coverage_is_not_the_latest_observation():
    from deploy.topton.session_shadow import portfolio_dates, portfolio_notes

    now = datetime(2026, 12, 28, tzinfo=timezone.utc)
    old = '2026-11-14T23:59:59+03:00'
    new = '2026-12-25T18:00:00+00:00'
    workspace = dict(as_of_min=old, as_of_max=new, statement_imports=[dict(as_of=old)],
                     positions=[dict(broker='tbank', as_of=new, private='never export')])
    dates = portfolio_dates(workspace, '2026-12-26T22:00:00Z', now)
    assert dates == dict(oldest='2026-11-14', statements='2026-11-14', newest='2026-12-25',
                         broker_positions='2026-12-25', telegram_checked='2026-12-27')
    assert portfolio_notes(dates) == ['Позиции Т-Банка — 2026-12-25', 'Выписки — 2026-11-14',
                                      'Проверка Telegram — 2026-12-27']
    with pytest.raises(ValueError):
        portfolio_dates(workspace, '2026-12-29T00:00:00Z', now)
