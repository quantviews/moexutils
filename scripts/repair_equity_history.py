"""Prepare/review an additive quote repair and same-date dividend correction.

No refetch or wholesale recomputation of existing prices/capitalizations. Freeze
all inputs before computing. Publication checks hashes and current tables, then
updates both tables atomically. Previous releases remain readable.
"""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
from moexutils import lake, stocks


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(table, version=None):
    suffix = f' AT (VERSION => {version})' if version is not None else ''
    return lake.query(f'SELECT * FROM lake.{table}{suffix} ORDER BY ticker,date')


def dividend_ratios(frame, div_folder, splits, renames):
    """Migrate same-date payments and reviewed unit contracts, preserving other inputs."""
    merged = stocks.apply_renames(frame, renames)
    results, events = [], []
    for (ticker,), part in merged.group_by('ticker'):
        part = part.sort('date')
        names = list(dict.fromkeys([ticker, *part['source_ticker'].unique().to_list()]))
        divs = pl.concat([stocks.load_dividends(t, div_folder).with_columns(src=pl.lit(i))
                          for i,t in enumerate(names)])
        divs = divs.filter(pl.col('src') == pl.col('src').min().over('closing_date'))
        dates = part['date'].to_list()
        raw = part['close'].to_numpy()
        split = stocks.adjust_for_splits(part, splits)['close'].to_numpy()
        overrides = stocks.load_dividend_ex_dates(ticker)
        ratio = np.ones(part.height)
        combined_ratio = np.ones(part.height)
        basis_ratio = np.ones(part.height)
        basis = stocks.load_dividend_basis(ticker)
        for (rec,), group in divs.group_by('closing_date'):
            if (group.height < 2 and basis != 'current') or rec > dates[-1]:
                continue
            pos = stocks.ex_dividend_pos(dates, rec, overrides.get(rec))
            if pos <= 0:
                continue
            def factor(value, current=False):
                prices = (split[pos-1],) if current else (raw[pos-1],split[pos-1])
                ys = [value/b for b in prices if np.isfinite(b) and b > 0]
                y = next((y for y in ys if 0 < y < .5), None)
                if y is None:
                    return 1.0  # same rejection rule as adj_close
                return 1-y
            amounts = group['dividend_value'].to_list()
            combination = factor(sum(amounts)) / np.prod([factor(v) for v in amounts])
            unit = factor(sum(amounts),basis=='current') / factor(sum(amounts))
            correction = combination * unit
            ratio[:pos] *= correction
            combined_ratio[:pos] *= combination
            basis_ratio[:pos] *= unit
            if correction == 1:
                continue
            events.append(dict(ticker=ticker,record_date=str(rec),ex_date=str(dates[pos]),
                               amounts=amounts,adjustment_ratio=float(correction),
                               combined_ratio=float(combination),basis_ratio=float(unit)))
        results.append(part.select('date',pl.col('source_ticker').alias('ticker'))
                       .with_columns(pl.Series('ratio',ratio),pl.Series('combined_ratio',combined_ratio),
                                     pl.Series('basis_ratio',basis_ratio)))
    return pl.concat(results), events


def prepare(report, metadata_root, div_folder):
    report.mkdir(parents=True,exist_ok=False)
    version = int(lake.snapshots()['snapshot_id'].max())
    old, adjusted = read('stocks',version),read('stocks_adjusted',version)
    old.write_parquet(report/'stocks-before.parquet')
    adjusted.write_parquet(report/'stocks-adjusted-before.parquet')
    read('stocks_adjusted',29889).write_parquet(report/'preserved-29889.parquet')
    inputs=report/'inputs'
    inputs.mkdir()
    shutil.copytree(div_folder,inputs/'dividends')
    shutil.copy2(metadata_root/'stock-index-base.xlsx',inputs/'shares.xlsx')
    for name in ['splits.csv','renames.csv','dividend_supplements.csv','dividend_ex_dates.csv','history_codes.csv','dividend_basis.csv']:
        shutil.copy2(Path(stocks.BASE_DIR)/'metadata'/name,inputs/name)
    external=Path(div_folder).parent/'metadata'/'splits.json'
    if external.exists():
        shutil.copy2(external,inputs/'splits.json')
    stocks.METADATA_FILE=str(inputs/'shares.xlsx')
    stocks.SPLITS_FILE=str(inputs/'splits.csv')
    stocks.EXTERNAL_SPLITS_FILE=str(inputs/'splits.json')
    stocks.RENAMES_FILE=str(inputs/'renames.csv')
    stocks.DIVIDEND_SUPPLEMENTS_FILE=str(inputs/'dividend_supplements.csv')
    stocks.DIVIDEND_EX_DATES_FILE=str(inputs/'dividend_ex_dates.csv')
    stocks.DIVIDEND_BASIS_FILE=str(inputs/'dividend_basis.csv')
    div_folder=str(inputs/'dividends')
    shares,splits,renames=stocks.load_shares(),stocks.load_splits(),stocks.load_renames()
    if shares.is_empty():
        raise ValueError('Share-count metadata is required')
    additions=[]
    for row in stocks.load_history_codes().iter_rows(named=True):
        raw=lake.query(f'SELECT * FROM lake.shares AT (VERSION => {version}) WHERE SECID=? AND date>=? AND date<?',
                       [row['secid'],date(2002,1,1),row['date']])
        raw.write_parquet(report/f"source-{row['secid']}.parquet")
        new=(raw.sort('VALUE',nulls_last=False).unique('date',keep='last').filter(pl.col('CLOSE').is_not_null())
             .select('date',pl.lit(row['ticker']).alias('ticker'),*[pl.col(a).alias(b) for a,b in
                [('OPEN','open'),('LOW','low'),('HIGH','high'),('CLOSE','close'),('WAPRICE','waprice'),
                 ('VOLUME','volume'),('VALUE','value_rub')]]))
        new=new.join(old.select('date','ticker'),on=['date','ticker'],how='anti')
        if new.is_empty():
            raise ValueError(f"No additional quotes: {row['ticker']}")
        additions.append(new)
    early=pl.concat(additions,how='vertical_relaxed').select(stocks.RAW_COLS)
    raw=pl.concat([old.select(stocks.RAW_COLS),early],how='vertical_relaxed').sort('ticker','date')
    ratios,events=dividend_ratios(raw,div_folder,splits,renames)
    corrected=old.join(ratios.select('date','ticker','ratio'),on=['date','ticker'],how='left').with_columns(
        (pl.col('adj_close')*pl.col('ratio').fill_null(1)).alias('adj_close')).drop('ratio')
    affected=set(early['ticker'])|{'UPRO'}
    enriched,skipped=stocks._recompute(raw.filter(pl.col('ticker').is_in(affected)),div_folder,True)
    extended=[]
    for ticker in early['ticker'].unique():
        first=corrected.filter(pl.col('ticker')==ticker).sort('date').row(0,named=True)
        calculated=enriched.filter((pl.col('ticker')==ticker)&(pl.col('date')==first['date']))['adj_close'].item()
        scale=first['adj_close']/calculated
        part=enriched.filter(pl.col('ticker')==ticker).join(early.select('date','ticker'),on=['date','ticker'],how='semi')
        extended.append(part.with_columns((pl.col('adj_close')*scale).alias('adj_close')))
    additions=pl.concat(extended).select(old.columns)
    after=pl.concat([corrected,additions],how='vertical_relaxed').sort('ticker','date')
    # Split classification must see the full history, including the 2015 IRAO event.
    extended_adjusted=stocks.adjust_for_splits(stocks.apply_renames(after,renames),splits)
    added_adjusted=extended_adjusted.join(adjusted.select('date','ticker'),on=['date','ticker'],how='anti')
    fixed_adjusted=adjusted.join(ratios.select('date','ticker','ratio').rename({'ticker':'source_ticker'}),on=['date','source_ticker'],how='left').with_columns(
        (pl.col('adj_close')*pl.col('ratio').fill_null(1)).alias('adj_close')).drop('ratio')
    after_adjusted=pl.concat([fixed_adjusted,added_adjusted.select(adjusted.columns)],how='vertical_relaxed').sort('ticker','date')
    for before,result in [(old,after),(adjusted,after_adjusted)]:
        cols=[c for c in before.columns if c!='adj_close']
        existing=result.join(before.select('date','ticker'),on=['date','ticker'],how='semi')
        assert_frame_equal(before.select(cols),existing.select(cols))
        assert not result.select('date','ticker').is_duplicated().any()
        assert result.filter(pl.col('adj_close')<=0).is_empty()
    after.write_parquet(report/'stocks-after.parquet')
    after_adjusted.write_parquet(report/'stocks-adjusted-after.parquet')
    ratios.write_parquet(report/'dividend-ratios.parquet')
    additions.write_parquet(report/'quote-additions.parquet')
    summary=dict(baseline_snapshot=version,added_rows=additions.height,events=events,skipped=skipped,
        code_commit=subprocess.check_output(['git','-C',stocks.BASE_DIR,'rev-parse','HEAD'],text=True).strip(),
        histories=additions.group_by('ticker').agg(pl.len(),pl.col('date').min().alias('first'),pl.col('date').max().alias('last')).to_dicts())
    (report/'summary.json').write_text(json.dumps(summary,default=str,indent=2),encoding='utf-8')
    manifest={str(p.relative_to(report)):digest(p) for p in report.rglob('*') if p.is_file()}
    (report/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(summary,default=str))


def publish(report):
    for name,expected in json.loads((report/'manifest.json').read_text()).items():
        assert digest(report/name)==expected,name
    summary=json.loads((report/'summary.json').read_text())
    preserved=summary.get('preserved_snapshot',29889)
    for version in [preserved,summary['baseline_snapshot']]:
        lake.pin_snapshot(version,'Before historical quote/dividend repair; FF_Moex')
    with lake.session() as con:
        con.execute('BEGIN')
        try:
            for table,stem in [('stocks','stocks'),('stocks_adjusted','stocks-adjusted')]:
                before=pl.read_parquet(report/f'{stem}-before.parquet')
                after=pl.read_parquet(report/f'{stem}-after.parquet')
                assert_frame_equal(before,con.execute(f'SELECT * FROM lake.{table} ORDER BY ticker,date').pl())
                delta=lake.changed_rows(before,after,['date','ticker'])
                con.register('_repair',delta)
                con.execute(f'DELETE FROM lake.{table} USING _repair WHERE lake.{table}.date=_repair.date AND lake.{table}.ticker=_repair.ticker')
                con.execute(f'INSERT INTO lake.{table} BY NAME SELECT * FROM _repair')
                con.unregister('_repair')
            con.execute('COMMIT')
        except BaseException:
            con.execute('ROLLBACK')
            raise
        released=int(con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0])
    (report/'publication.json').write_text(json.dumps({'snapshot_id':released,'verified':False}),encoding='utf-8')
    lake.pin_snapshot(released,'Restored early quotes and combined dividends; FF_Moex')
    for table,stem in [('stocks','stocks'),('stocks_adjusted','stocks-adjusted')]:
        assert_frame_equal(read(table,released),pl.read_parquet(report/f'{stem}-after.parquet'))
    assert_frame_equal(read('stocks_adjusted',preserved),pl.read_parquet(report/f'preserved-{preserved}.parquet'))
    (report/'publication.json').write_text(json.dumps({'snapshot_id':released,'verified':True}),encoding='utf-8')
    print(released)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report-dir',required=True,type=Path)
    p.add_argument('--metadata-root',type=Path)
    p.add_argument('--dividends-root',type=Path)
    p.add_argument('--apply',action='store_true')
    args=p.parse_args()
    if args.apply:
        publish(args.report_dir)
    else:
        if not args.metadata_root or not args.dividends_root:
            p.error('Preparation requires --metadata-root and --dividends-root')
        prepare(args.report_dir,args.metadata_root,args.dividends_root)
