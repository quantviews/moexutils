"""Read back the final paired catalog and verify all latest tables and pinned stock versions."""
import json
import os
import subprocess
import sys

import paired_run as pair


def details():
    import pathlib
    sys.path.insert(0, str(pathlib.Path.cwd()))
    from moexutils import lake
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        con.execute("SET TimeZone='Europe/Moscow'")
        def rows(query):
            return con.execute(query).fetchall()
        pins = rows('SELECT snapshot_id FROM lake.snapshot_pins ORDER BY 1')
        run = rows('SELECT run_id,finished,status,warnings,issues FROM lake.update_runs ORDER BY run_id DESC LIMIT 1')[0]
        audit = dict(
            seconds=round((run[1]-run[0]).total_seconds(), 2),
            started=run[0], finished=run[1], status=run[2], warnings=run[3], issues=run[4],
            findings=rows('SELECT "check",object,detail FROM lake.quality_log '
                          'WHERE run_id=(SELECT max(run_id) FROM lake.update_runs) ORDER BY 1,2,3'),
            markets={t: rows(f'SELECT max(date), count(*) FROM lake.{t}')[0] for t in
                     ['indexes','indexes_all','stocks_adjusted','bonds','futures','currency_fixings']},
            pins={str(v): rows(f'SELECT count(*),bit_xor(hash(s)) FROM (SELECT * FROM lake.stocks AT (VERSION => {int(v)})) AS s')[0]
                  for v, in pins})
        con.execute("COPY (SELECT * FROM lake.options_series ORDER BY name) TO ? (FORMAT PARQUET)",
                    [str(pair.ROOT/'series.parquet')])
    from moexutils import perpetual_audit, perpetual_data, perpetual_monitor
    report = perpetual_audit.export(compare=True, output=pair.ROOT/'funding-check')
    issues = perpetual_monitor.check_bundle(perpetual_data.read_cny_bundle(report))
    audit['funding'] = sorted(row for row in issues.rows() if row[0]=='perpetual_funding_disputed')
    print(json.dumps(audit, default=str))


def audit():
    root = pair.ROOT
    if not pair.WIN:
        os.umask(0o077)
        if subprocess.check_output(['findmnt','-no','SOURCE','/data'], text=True).strip() != '/dev/mapper/ubuntu--vg-data':
            raise RuntimeError('Missing data mount')
    after = json.loads((root/'after.json').read_bytes())
    db = 'moex_pair_check'
    output = root/'final.dump'
    resume = sys.argv[1:] == ['resume-audit']
    if output.exists() and not resume:
        raise FileExistsError(output)
    pair.pg('pg_ctl','-D',str(pair.PG),'-l',str(root/'postgres.log'),'-w','start')
    try:
        if pair.sql('show data_directory').replace('\\','/').lower() != pair.PG.as_posix().lower():
            raise ValueError('Wrong cluster')
        if not resume:
            pair.pg('pg_dump','--no-password','-Fc','-d',pair.DB,'-f',str(output))
            pair.pg('createdb','--maintenance-db=postgres',db)
            pair.pg('pg_restore','--exit-on-error','--single-transaction','--no-acl','--no-owner','-d',db,str(output))
        pair.DB = db
        if pair.inspect('restored') != after:
            raise RuntimeError('Final catalog mismatch')
        env = pair.environment()
        result = json.loads(subprocess.check_output(
            [sys.executable, str(root/'paired_audit.py'), 'details'], env=env, cwd=pair.PROJECT, timeout=600))
        (root/'audit.json').write_text(json.dumps(result, indent=2, sort_keys=True), encoding='utf8')
        print('Verified final catalog', after['version'], result['status'], result['seconds'], result['markets'])
    finally:
        pair.pg('pg_ctl','-D',str(pair.PG),'-w','stop')


if __name__ == '__main__':
    if sys.argv[1:] == ['details']:
        details()
    else:
        audit()
