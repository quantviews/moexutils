from datetime import date
import json
import polars as pl
import pytest
from moexutils import lake
from scripts.repair_equity_history import digest, publish


@pytest.mark.parametrize('concurrent',[False,True])
def test_atomic_history_publication_and_concurrent_writer(tmp_path,monkeypatch,concurrent):
    monkeypatch.setenv('MOEX_LAKE_CATALOG','ducklake:'+(tmp_path/'catalog.ducklake').as_posix())
    monkeypatch.setattr(lake,'LAKE_DATA_PATH',str(tmp_path/'data'))
    old=pl.DataFrame({'date':[date(2011,11,21)],'ticker':['SBER'],'close':[75.99], 'adj_close':[40.]})
    new=pl.concat([old.with_columns(pl.lit(date(2011,11,18)).alias('date')),old]).with_columns(pl.col('adj_close')*.99)
    lake.write('stocks',old)
    lake.write('stocks_adjusted',old.with_columns(source_ticker=pl.lit('SBER')))
    baseline=int(lake.snapshots()['snapshot_id'].max())
    report=tmp_path/'report'
    report.mkdir()
    for table,stem in [('stocks','stocks'),('stocks_adjusted','stocks-adjusted')]:
        before=lake.query(f'SELECT * FROM lake.{table} ORDER BY ticker,date')
        after=new if table=='stocks' else new.with_columns(source_ticker=pl.lit('SBER'))
        before.write_parquet(report/f'{stem}-before.parquet')
        after.write_parquet(report/f'{stem}-after.parquet')
        if table=='stocks_adjusted':
            before.write_parquet(report/f'preserved-{baseline}.parquet')
    (report/'summary.json').write_text(json.dumps({'baseline_snapshot':baseline,'preserved_snapshot':baseline}))
    (report/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in report.iterdir()}))
    if concurrent:
        # A conflicting change in the SECOND table must roll back edits to the first.
        lake.write('stocks_adjusted',old.with_columns(source_ticker=pl.lit('SBER'),close=pl.lit(99.)))
        with pytest.raises(AssertionError):
            publish(report)
        assert lake.query('SELECT close FROM lake.stocks')['close'].to_list()==[75.99]
    else:
        publish(report)
        assert json.loads((report/'publication.json').read_text())['verified']
        assert lake.query('SELECT count(*) AS n FROM lake.stocks')['n'].item()==2
        assert lake.query(f'SELECT adj_close FROM lake.stocks AT (VERSION => {baseline})')['adj_close'].item()==40.
