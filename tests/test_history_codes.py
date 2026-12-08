from datetime import date
import polars as pl
from moexutils import stocks


def test_cutover_and_preferred_shares():
    d = date.fromisoformat
    assert stocks.stock_history_intervals('SBER', '2011-11-18', '2011-11-22') == [
        ('SBER03', d('2011-11-18'), d('2011-11-20')),
        ('SBER', d('2011-11-21'), d('2011-11-22'))]
    assert stocks.stock_history_intervals('SBERP', '2010-01-01', '2010-12-31')[0][0] == 'SBERP03'
    assert stocks.stock_history_intervals('TATNP', '2010-01-01', '2010-12-31')[0][0] == 'RU14TATN3014'
    assert stocks.stock_history_intervals('SBER', '2026-01-01', '2026-01-02') == [
        ('SBER', d('2026-01-01'), d('2026-01-02'))]
    assert stocks.stock_history_intervals('SBER', '2012-01-01', '2011-01-01') == []


def test_fetch_clips_intervals_and_preserves_quote_units(monkeypatch):
    def history(market, code, start, end, session, columns):
        return pl.DataFrame({'date':[date(2011,11,18),date(2011,11,21)],
            'BOARDID':['EQBR']*2, 'OPEN':[.035,.0326], 'LOW':[.035,.0326],
            'HIGH':[.035,.0326], 'CLOSE':[.035,.0326], 'WAPRICE':[.035,.0326],
            'VOLUME':[100.,200.], 'VALUE':[3.5,6.52]})
    monkeypatch.setattr(stocks.iss, 'security_history', history)
    result = stocks.fetch_stock('IRAO', '2011-11-18', '2011-11-21')
    assert result.height == 2
    assert result['ticker'].to_list() == ['IRAO','IRAO']
    assert result['close'].to_list() == [.035,.0326]
