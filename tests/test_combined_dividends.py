from datetime import date
import numpy as np
import polars as pl
from moexutils import stocks


def test_reviewed_friday_ex_date_before_sunday_record():
    thu, fri, sun = date(2026, 12, 10), date(2026, 12, 11), date(2026, 12, 13)
    prices = pl.DataFrame({'date': [thu, fri], 'ticker': ['TEST'] * 2, 'close': [100., 94.]})
    divs = pl.DataFrame({'closing_date': [sun], 'dividend_value': [6.]})
    for frame, reviewed, expected in [(prices.head(1), {sun: fri}, [100.]),
                                      (prices, {}, [100., 94.]), (prices, {sun: fri}, [94., 94.])]:
        out, _ = stocks.adj_close(frame, divs, ex_dates=reviewed)
        np.testing.assert_allclose(out['adj_close'], expected)


def test_same_date_payments_are_one_cash_flow():
    dates=[date(2024,7,9),date(2024,7,10),date(2024,7,11)]
    prices=pl.DataFrame({'date':dates,'ticker':['TEST']*3,'close':[100.,70.,71.]})
    split=pl.DataFrame(schema={'ticker':pl.String,'date':pl.Date,'ratio':pl.Float64,'kind':pl.String})
    divs=pl.DataFrame({'closing_date':[dates[1],dates[1]],'dividend_value':[10.,20.]})
    out, skipped=stocks.adj_close(prices, divs, split, ex_dates={})
    np.testing.assert_allclose(out['adj_close'],[70.,70.,71.])
    assert skipped == []
    # Announced distributions after the available history remain excluded.
    future=divs.with_columns(pl.lit(date(2024,8,1)).alias('closing_date'))
    out, _=stocks.adj_close(prices,future,split,ex_dates={})
    np.testing.assert_allclose(out['adj_close'],prices['close'])


def test_combined_threshold_is_checked_once():
    dates=[date(2024,7,9),date(2024,7,10)]
    prices=pl.DataFrame({'date':dates,'ticker':['TEST']*2,'close':[100.,40.]})
    divs=pl.DataFrame({'closing_date':[dates[1]]*2,'dividend_value':[30.,30.]})
    splits=pl.DataFrame(schema={'ticker':pl.String,'date':pl.Date,'ratio':pl.Float64,'kind':pl.String})
    out,skipped=stocks.adj_close(prices,divs,splits,ex_dates={})
    assert skipped == [(dates[1],60.)]
    np.testing.assert_allclose(out['adj_close'],prices['close'])
