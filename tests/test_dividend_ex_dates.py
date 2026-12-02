import datetime as dt

import polars as pl
import pytest
from moexutils import stocks


def test_reviewed_ex_date_handles_no_trade_days(tmp_path, monkeypatch):
    path = tmp_path / 'ex.csv'
    path.write_text('ticker,closing_date,ex_dividend_date\nAGRO,2015-05-22,2015-05-21\n', encoding='utf-8')
    monkeypatch.setattr(stocks, 'DIVIDEND_EX_DATES_FILE', str(path))
    dates = [dt.date(2015, 5, n) for n in [14, 15, 18, 25]]
    prices = pl.DataFrame({'ticker': ['AGRO'] * 4, 'date': dates, 'close': [443., 444., 429., 434.]})
    divs = pl.DataFrame({'closing_date': [dt.date(2015, 5, 22)], 'dividend_value': [23.462588]})
    splits = pl.DataFrame(schema={'ticker': pl.String, 'date': pl.Date, 'ratio': pl.Float64, 'kind': pl.String})
    adjusted, skipped = stocks.adj_close(prices, divs, splits)
    factor = 1 - 23.462588 / 429
    assert not skipped
    assert adjusted['adj_close'].to_list() == pytest.approx([443*factor, 444*factor, 429*factor, 434])
    assert stocks.ex_dividend_pos(dates, '2015-05-22', '2015-05-21') == 3
    assert stocks.load_dividend_ex_dates('OTHER') == {}


def test_duplicate_or_invalid_ex_date_is_rejected(tmp_path):
    path = tmp_path / 'ex.csv'
    path.write_text('ticker,closing_date,ex_dividend_date\nAGRO,2015-05-22,2015-05-21\nAGRO,2015-05-22,2015-05-21\n', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate'):
        stocks.load_dividend_ex_dates('AGRO', str(path))
    path.write_text('ticker,closing_date,ex_dividend_date\nAGRO,2015-05-22,2015-05-25\n', encoding='utf-8')
    with pytest.raises(ValueError, match='invalid'):
        stocks.load_dividend_ex_dates('AGRO', str(path))
