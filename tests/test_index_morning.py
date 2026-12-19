from datetime import date, datetime
from types import SimpleNamespace

import polars as pl
import pytest

from deploy.topton import index_morning as morning
from moexutils import lake, stocks


DATES = [date(2026, 12, 11), date(2026, 12, 14)]


def test_pre_0800_requires_previous_trading_day():
    from datetime import timedelta

    def trading_day(day):
        while day.weekday() > 4:
            day -= timedelta(days=1)
        return day

    days = morning.expected_dates(date(2026, 12, 15), trading_day)
    assert len(days) == 21 and days[-2:] == DATES
    assert morning.expected_dates(date(2026, 12, 14), trading_day)[-1] == DATES[0]


@pytest.mark.parametrize('fault', ['missing', 'null', 'wrong_board', 'session', 'duplicate', 'ok'])
def test_sndx_pair_update(tmp_path, monkeypatch, fault):
    monkeypatch.setenv('MOEX_LAKE_CATALOG', 'ducklake:' + (tmp_path/'catalog.ducklake').as_posix())
    monkeypatch.setattr(lake, 'LAKE_DATA_PATH', str(tmp_path/'lake'))
    first = pl.DataFrame(dict(date=[DATES[0]]*2, ticker=list(morning.TICKERS),
                              BOARDID=['SNDX']*2, close=[1., 1.], value_rub=[10., 10.], volume=[2., 2.]))
    lake.write('indexes', first)

    def history(market, ticker, start, end, session, columns):
        assert [start, end] == DATES
        raw = pl.DataFrame(dict(date=DATES, BOARDID=['SNDX']*2, TRADINGSESSION=['3']*2,
                                TRADE_SESSION_DATE=list(map(str, DATES)),
                                CLOSE=[1., 2.], VALUE=[10., 10.], VOLUME=[2., 2.]))
        if ticker == 'RGBITR':
            if fault == 'missing':
                return raw.head(1)
            if fault == 'null':
                return raw.with_columns(pl.lit(None, dtype=pl.Float64).alias('CLOSE'))
            if fault == 'wrong_board':
                return raw.with_columns(pl.lit('OTHER').alias('BOARDID'))
            if fault == 'session':
                return raw.with_columns(pl.lit('5').alias('TRADINGSESSION'))
            if fault == 'duplicate':
                return pl.concat([raw, raw.tail(1)])
        return raw

    monkeypatch.setattr(stocks.iss, 'security_history', history)

    def update():
        return stocks.update_indexes(morning.TICKERS, closed_dates=DATES)

    if fault != 'ok':
        with pytest.raises(ValueError):
            update()
        assert lake.query('SELECT count(*) FROM lake.indexes').item() == 2
    else:
        assert update() == 2
        assert update() == 0
        assert lake.query('SELECT count(*) FROM lake.indexes').item() == 4


def test_reject_stale_consumer_snapshot():
    now = datetime(2026, 12, 15, 6, 35, tzinfo=morning.MSK)
    rows = [(t, day, 123.) for t in morning.TICKERS for day in DATES]
    con = SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchone=lambda: (7, now), fetchall=lambda: rows))
    signals = {k: dict(snapshot=6, vintage_id=morning.DB+'/snapshot/6', period=str(DATES[-1]))
               for k in morning.TICKERS}
    monitor = SimpleNamespace(market_inputs=lambda *_: signals,
                              assess=lambda *_: (signals, {}, dict(status='complete')))
    with pytest.raises(ValueError, match='Consumer'):
        morning.verify(con, DATES, monitor, now)
