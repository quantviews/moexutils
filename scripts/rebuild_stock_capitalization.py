"""Audit and optionally publish capitalization fixes; report directory must be new."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import polars as pl
from polars.testing import assert_frame_equal

from moexutils import lake, stocks


def rebuild(report, *, apply=False, preserve_snapshot=29885):
    report = Path(report)
    report.mkdir(parents=True, exist_ok=False)
    baseline = int(lake.snapshots()['snapshot_id'].max())

    def read(table, version=None):
        source = f'lake.{table}' + (f' AT (VERSION => {version})' if version is not None else '')
        return lake.query(f'SELECT * FROM {source} ORDER BY ticker,date')

    old, adjusted = read('stocks', baseline), read('stocks_adjusted', baseline)
    preserved = read('stocks_adjusted', preserve_snapshot)
    old.write_parquet(report/'stocks-before.parquet')
    adjusted.write_parquet(report/'stocks-adjusted-before.parquet')
    preserved.write_parquet(report/f'stocks-adjusted-{preserve_snapshot}.parquet')
    shares, splits = stocks.load_shares(), stocks.load_splits()
    shares.write_parquet(report/'share-snapshots.parquet')
    splits.write_parquet(report/'split-events.parquet')
    new = pl.concat([stocks.market_cap(part, shares, splits) for part in old.partition_by('ticker')])
    unchanged = [c for c in old.columns if c not in ('shares', 'market_cap')]
    assert_frame_equal(old.select(unchanged), new.select(unchanged))
    delta = lake.changed_rows(old, new, ['date', 'ticker'])
    delta.write_parquet(report/'stocks-changes.parquet')
    updates = delta.select('date', 'ticker', 'shares', 'market_cap')
    revised_adjusted = (adjusted.drop('shares', 'market_cap').join(
        updates.rename({'ticker': 'source_ticker'}), on=['date', 'source_ticker'], how='inner')
        .select(adjusted.columns))
    revised_adjusted.write_parquet(report/'stocks-adjusted-changes.parquet')
    events = []
    for event in splits.to_dicts():
        part = old.filter(pl.col('ticker') == event['ticker'])
        changed = delta.filter(pl.col('ticker') == event['ticker'])
        events.append(dict(**event, history_rows=part.height,
            price_jump=stocks.price_jump_matches(part['date'].to_list(), part['close'].to_list(),
                                                event['date'], event['ratio']),
            changed_rows=changed.height, changed_from=changed['date'].min(), changed_to=changed['date'].max()))
    summary = dict(created_at=datetime.now(timezone.utc).isoformat(), applied=False,
        baseline_snapshot=baseline, preserved_snapshot=preserve_snapshot,
        code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        stocks_changed=delta.height, adjusted_changed=revised_adjusted.height, events=events)
    if apply and delta.height:
        for version in sorted({baseline, preserve_snapshot}):
            lake.pin_snapshot(version, 'Before capitalization correction; FF_Moex')
        expected = int(lake.snapshots()['snapshot_id'].max())
        with lake.session() as con:
            con.execute('BEGIN')
            try:
                current = int(con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0])
                if current != expected:
                    raise RuntimeError('Catalog changed during preparation; repeat audit')
                # Do not overwrite another writer's work before or after pinning.
                assert_frame_equal(old, con.execute('SELECT * FROM lake.stocks ORDER BY ticker,date').pl())
                assert_frame_equal(adjusted, con.execute('SELECT * FROM lake.stocks_adjusted ORDER BY ticker,date').pl())
                con.register('_cap_updates', updates)
                for table, ticker in [('stocks', 'ticker'), ('stocks_adjusted', 'source_ticker')]:
                    con.execute(f'UPDATE lake.{table} AS t SET shares=d.shares, market_cap=d.market_cap '
                                f'FROM _cap_updates AS d WHERE t.date=d.date AND t.{ticker}=d.ticker')
                con.execute('COMMIT')
            except BaseException:
                con.execute('ROLLBACK')
                raise
            released = int(con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0])
        summary.update(applied=True, released_snapshot=released)
        (report/'publication.json').write_text(json.dumps(summary, default=str, indent=2), encoding='utf-8')
        lake.pin_snapshot(released, 'Corrected capitalization release; FF_Moex')
        after, after_adjusted = read('stocks', released), read('stocks_adjusted', released)
        assert_frame_equal(old.select(unchanged), after.select(unchanged))
        adjusted_unchanged = [c for c in adjusted.columns if c not in ('shares', 'market_cap')]
        assert_frame_equal(adjusted.select(adjusted_unchanged), after_adjusted.select(adjusted_unchanged))
        assert lake.changed_rows(after, new, ['date', 'ticker']).is_empty()
        assert lake.changed_rows(after_adjusted, revised_adjusted, ['date', 'ticker']).is_empty()
        assert_frame_equal(preserved, read('stocks_adjusted', preserve_snapshot))
        after.write_parquet(report/'stocks-after.parquet')
        after_adjusted.write_parquet(report/'stocks-adjusted-after.parquet')
        summary['verified'] = True
    (report/'summary.json').write_text(json.dumps(summary, default=str, indent=2), encoding='utf-8')
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in report.iterdir() if p.is_file()}
    (report/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(summary, default=str, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', required=True, type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--preserve-snapshot', type=int, default=29885)
    args = parser.parse_args()
    rebuild(args.report_dir, apply=args.apply, preserve_snapshot=args.preserve_snapshot)
