from datetime import date
import numpy as np
import polars as pl
import pytest
from moexutils import stocks


@pytest.mark.parametrize('ratio,prices,dividend,expected',[
    (100.,[10000.,9000.,90.],10.,[90.,90.,90.]),
    (.01,[.04,.039,3.9],.1,[3.9,3.9,3.9]),
])
def test_normalized_dividend_matches_split_price_units(ratio,prices,dividend,expected):
    dates=[date(2024,1,9),date(2024,1,10),date(2024,2,1)]
    frame=pl.DataFrame({'date':dates,'ticker':['TEST']*3,'close':prices})
    divs=pl.DataFrame({'closing_date':[dates[1]],'dividend_value':[dividend]})
    splits=pl.DataFrame({'ticker':['TEST'],'date':[dates[2]],'ratio':[ratio],'kind':['price']})
    out,skipped=stocks.adj_close(frame,divs,splits,ex_dates={},dividend_basis='current')
    np.testing.assert_allclose(out['adj_close'],expected)
    assert not skipped


def test_restated_iss_prices_are_not_split_twice():
    dates=[date(2024,1,9),date(2024,1,10),date(2024,2,1)]
    frame=pl.DataFrame({'date':dates,'ticker':['GMKN']*3,'close':[100.,90.,90.]})
    divs=pl.DataFrame({'closing_date':[dates[1]],'dividend_value':[10.]})
    splits=pl.DataFrame({'ticker':['GMKN'],'date':[dates[2]],'ratio':[100.],'kind':['auto']})
    out,skipped=stocks.adj_close(frame,divs,splits,ex_dates={})
    np.testing.assert_allclose(out['adj_close'],[90.,90.,90.])
    assert not skipped
