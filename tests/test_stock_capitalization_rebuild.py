import datetime as dt
import json

import polars as pl
import pytest

from moexutils import lake, stocks
from scripts.rebuild_stock_capitalization import rebuild


def test_atomic_capitalization_release_preserves_previous_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv('MOEX_LAKE_CATALOG', 'ducklake:' + (tmp_path/'catalog.ducklake').as_posix())
    monkeypatch.setattr(lake, 'LAKE_DATA_PATH', str(tmp_path/'data'))
    dates = [dt.date(2024, 7, 1), dt.date(2024, 7, 15)]
    old = pl.DataFrame({'date': dates, 'ticker': ['VTBR'] * 2, 'close': [0.01, 50.0],
                       'shares': [50000.0] * 2, 'market_cap': [500.0, 2500000.0], 'adj_close': [49.0] * 2})
    lake.write('stocks', old)
    lake.write('stocks_adjusted', old.with_columns(pl.lit('VTBR').alias('source_ticker')))
    previous = int(lake.snapshots()['snapshot_id'].max())
    monkeypatch.setattr(stocks, 'load_shares', lambda: pl.DataFrame({
        'ticker': ['VTBR'], 'date': [dt.date(2024, 6, 21)], 'shares': [50000.0]}))
    monkeypatch.setattr(stocks, 'load_splits', lambda: pl.DataFrame({
        'ticker': ['VTBR'], 'date': [dates[1]], 'ratio': [0.0002], 'kind': ['auto']}))
    rebuild(tmp_path/'dry', preserve_snapshot=previous)
    assert int(lake.snapshots()['snapshot_id'].max()) == previous
    rebuild(tmp_path/'release', apply=True, preserve_snapshot=previous)
    summary = json.loads((tmp_path/'release/summary.json').read_text())
    assert summary['verified'] and summary['stocks_changed'] == summary['adjusted_changed'] == 1
    released = summary['released_snapshot']
    for table in ['stocks', 'stocks_adjusted']:
        current = lake.query(f'SELECT market_cap FROM lake.{table} AT (VERSION => {released}) ORDER BY date')
        assert current['market_cap'].to_list() == [500.0, 500.0]
        before = lake.query(f'SELECT market_cap FROM lake.{table} AT (VERSION => {previous}) ORDER BY date')
        assert before['market_cap'].to_list() == [500.0, 2500000.0]
    assert set(lake.query('SELECT snapshot_id FROM lake.snapshot_pins')['snapshot_id']) == {previous, released}
    with pytest.raises(FileExistsError):
        rebuild(tmp_path/'release', apply=True, preserve_snapshot=previous)
