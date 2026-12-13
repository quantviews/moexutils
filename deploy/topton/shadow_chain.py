"""Read the completed nightly snapshot. No scheduler, publishing or signal generation."""
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile

import polars as pl


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_mxi(cc, data, futures):
    pointer = data/'reports/mxi-forward-input/latest.json'
    meta = read(pointer)
    info = cc.mxi_details(data, futures)
    decision = info['last_decision']
    require(decision and sha(pointer) == decision['input_version'], 'Unmatched MXI decision')
    require(all(info['checksums'].values()), 'MXI hash mismatch')
    day = decision['session']
    journal = futures/'outputs/mxi-forward-v1'
    cutoff = datetime.fromisoformat(read(journal/'decisions'/f'{day}.json')['cutoff'])
    require(meta['session_date'] == day == cutoff.date().isoformat(), 'Wrong MXI session')
    frames = {}
    for key in ('positions', 'calendar', 'tradable'):
        require(datetime.fromisoformat(meta[key]['available_at']) <= cutoff, 'Late MXI input')
        frames[key] = pl.read_parquet(cc.mxi_path(data, meta[key]['path']))
    positions = frames['positions']
    require(positions.height and set(positions['asset']) == {'MXI'}
            and set(positions['is_fiz']) == {0, 1}
            and positions.unique(['date', 'is_fiz']).height == positions.height
            and positions.group_by('date').len()['len'].min() == 2, 'Incomplete MXI groups')
    require(day in set(map(str, frames['calendar']['date']))
            and [(str(d), v) for d, v in frames['tradable'].select('date', 'tradable').rows()]
            == [(day, True)], 'Unconfirmed session')
    recorded = [read(f) for f in (journal/'events').glob('*.json')]
    accepted = [e['decision_sha256'] for e in recorded if e['status'] == 'signal_recorded']
    sessions = [read(f)['session_date'] for f in (journal/'decisions').glob('*.json')]
    require(len(accepted) == len(set(accepted)) == len(sessions) == len(set(sessions))
            and set(accepted) == {sha(f) for f in (journal/'decisions').glob('*.json')},
            'Duplicate or missing MXI decision')
    return dict(decision, decisions=len(sessions), position_rows=positions.height)


def checked_inputs(finance, data, root, work):
    from src.config import load_config
    from src.data_loader import load_market_data
    from src.input_archive import restore

    archive = read(root/'audit.json')['candidate']['archive_sha256']
    cfg, old, manifest = restore(data/'versions/vectorbt', archive)
    current_cfg = load_config()
    require(cfg.to_dict() == current_cfg.to_dict(), 'Strategy config changed')
    current_cfg.data.cache_dir = str(work/'cache')
    new = load_market_data(current_cfg, use_cache=False)
    changes = []
    details = {}
    for field, frame in vars(old).items():
        actual = getattr(new, field)
        if isinstance(frame, dict):
            if frame.keys() != actual.keys() or any(not v.equals(actual[k]) for k, v in frame.items()):
                changes.append(field)
        elif frame is None:
            if actual is not None:
                changes.append(field)
        elif not frame.equals(actual):
            changes.append(field)
            if field == 'rusfar':
                details[field] = dict(common_equal=frame.equals(actual.reindex(frame.index)),
                                      added=[str(x.date()) for x in actual.index.difference(frame.index)],
                                      missing=[str(x.date()) for x in frame.index.difference(actual.index)])
    anchor = read(finance/'vectorbt/config/revalidation_baseline.json')
    folder = finance/'vectorbt/outputs/snapshots'/anchor['data_end']
    for name in ('manifest.json', 'returns.parquet'):
        require(sha(folder/name) == anchor[name.split('.')[0]+'_sha256'], 'Baseline changed')
    return dict(archive=archive, historical_version=manifest['input_version'], changed_panels=changes,
                differences=details,
                stocks=len(new.close.columns), through=str(new.close.index.max().date()))


def once(root, market, work):
    finance, data = root/'finance', market/'data'
    from moexutils import control_center as cc, lake
    from moex_analytics.bonds import dirty_price_from_quote
    from refresh_dividends import verify

    source = read(root/'sources.json')
    require(all(sha(root/p) == h for p, h in source.items()), 'Staged inputs changed')
    after, audit = read(market/'after.json'), read(market/'audit.json')
    sid = after['version']
    require(after == read(market/'restored.json'), 'Restored catalog differs')
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        snaps = [r[0] for r in con.execute("SELECT snapshot_id FROM ducklake_snapshots('lake') ORDER BY 1").fetchall()]
        require(snaps == after['snapshots'] and snaps[-1] == sid, 'Unmatched snapshot')
        current = con.execute('SELECT run_id,finished,status,issues FROM lake.update_runs ORDER BY 1 DESC LIMIT 1').fetchone()
        require(str(current[0]) == audit['started'] and str(current[1]) == audit['finished']
                and current[2] == audit['status'] and current[3] == audit['issues'], 'Wrong nightly run')
        qc = con.execute('SELECT "check",object,detail FROM lake.quality_log WHERE run_id=? ORDER BY 1,2,3',
                         [current[0]]).fetchall()
        require([list(row) for row in qc] == audit['findings'], 'QC drift')
        bonds = con.execute("""SELECT SECID,date,CLOSE,FACEVALUE,ACCINT FROM lake.bonds
            WHERE BOARDID='TQOB' AND date=(SELECT max(date) FROM lake.bonds)
            AND CLOSE>0 AND FACEVALUE>0 AND ACCINT>=0 ORDER BY SECID""").fetchall()
    versions = data/'reports/dividends-pilot-20261212-accepted'
    release = verify(versions, read(versions/'latest.json'))
    dividends = read(release/'manifest.json')
    for folder in (finance/'dividends/data', market/'finance/dividends/data'):
        files = {f.stem: sha(f) for f in folder.glob('*.csv')}
        require(files == {t: dividends['files'][f'data/{t}.csv'] for t in dividends['tickers']},
                'Dividend inputs differ from nightly or release')
    for name in ('splits.csv', 'renames.csv', 'dividend_supplements.csv', 'dividend_basis.csv'):
        path = Path('moexutils/metadata')/name
        require(sha(finance/path) == sha(market/'finance'/path), 'Corporate action mismatch')
    futures = finance/'futures-analytics'
    mxi = check_mxi(cc, data, futures)
    subprocess.run([sys.executable, 'scripts/build_mxi_today.py', '--output', str(work/'mxi.html')],
                   cwd=futures, check=True, timeout=90)
    vectors = checked_inputs(finance, data, root, work)
    prices = [(s, dirty_price_from_quote(c, n, a)) for s, _, c, n, a in bonds]
    require(prices and len(prices) == len(dict(prices)), 'Missing or duplicate OFZ quotes')
    doc = cc.collect(root/'inventory', finance, root/'absent', data, root/'absent')
    # Keep the original status and truthful timestamps. This job did not run the writer.
    doc['source_id'] = 'financial_analytics_shadow'
    states = {}
    for record in doc['records']:
        name = record['name']
        if name in ('moexutils', 'moex-data'):
            record['details']['shadow_qc'] = dict(status=audit['status'], findings=audit['findings'])
            record['details']['shadow_run'] = dict(start=audit['started'], end=audit['finished'],
                                                 snapshot=sid, dividend_release=release.name,
                                                 replay=dividends['replay'])
        if name == 'vectorbt':
            record['details']['shadow_inputs'] = vectors
        if name == 'moex-analytics':
            record['details']['shadow_ofz_count'] = len(prices)
        states[name] = [record['state'], record['errors']]
    require(len(states) == len(doc['records']) == 6 and int(lake.snapshots()['snapshot_id'].max()) == sid,
            'Invalid export or concurrent update')
    dest = work/'financial-shadow'
    export = cc.publish(doc, dest)
    require(sha(export) == read(dest/'latest.json')['sha256'], 'Corrupt shadow export')
    require(all(sha(root/p) == h for p, h in source.items()), 'Input mutation')
    return dict(snapshot=sid, nightly=audit['started'], qc=audit['findings'], dividends=release.name,
                replay=dividends['replay'], mxi=mxi, vector=vectors, ofz=len(prices),
                quotes=hashlib.sha256(json.dumps(prices).encode()).hexdigest(), states=states,
                source_sha256=sha(root/'sources.json'), mxi_report=sha(work/'mxi.html'),
                projects={r['name']: r['project_id'] for r in doc['records']})


def main():
    market = Path(os.environ['MOEX_DATA_ROOT']).resolve().parent
    require(market in (Path('/data/moex/market'), Path('/data/moex/validation'))
            and Path(os.environ['MOEX_DATA_ROOT']).resolve() == market/'data'
            and os.environ['MOEX_PG_HOST'] == str(market/'socket')
            and os.environ['MOEX_NO_NOTIFY'] == '1', 'Outside TOPTON shadow')
    root = Path.cwd().resolve()
    for name in ('moexutils', 'dividends', 'vectorbt', 'moex-analytics', 'futures-analytics'):
        sys.path.insert(0, str(root/'finance'/name))
    work = Path(tempfile.mkdtemp(prefix='shadow-', dir=root.parent))
    print(work, flush=True)
    result = once(root, market, work)
    html = (work/'mxi.html').read_text(encoding='utf8')
    normalized, count = re.subn(r'Страница собрана \d{2}\.\d{2}\.\d{4} \d{2}:\d{2}', 'Страница собрана', html)
    require(count == 1, 'Unknown MXI report format')
    result['mxi_content'] = hashlib.sha256(normalized.encode()).hexdigest()
    (work/'comparison.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'qc'}))


if __name__ == '__main__':
    main()
