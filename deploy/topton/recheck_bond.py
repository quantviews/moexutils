"""Read-only recheck of a single failed size lookup in a closed shadow session."""
import hashlib
import re
from datetime import date, datetime


def failed_bond(log):
    warnings = [line for line in log.splitlines() if '[WARN]' in line or '[ERROR]' in line]
    if len(warnings) == 1:
        match = re.fullmatch(r"\[WARN\] .*Bond size sources disagree for 1 bonds: \['([A-Z0-9]{12})'\]", warnings[0])
        if match:
            return match[1]
    raise ValueError('Not an isolated bond size failure')


def recheck(run, period, actual, dates, status, warnings):
    from moexutils import history, iss, lake

    if (status != 'error' or warnings != 1 or date.fromisoformat(period) >= date.today()
            or len(dates) != 4 or set(dates.values()) != {period}):
        raise ValueError('Not a closed, matching market session')
    log = run / 'update.log'
    secid = failed_bond(log.read_text(encoding='utf8'))
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        start, end = con.execute("select run_id,finished from lake.update_runs order by run_id desc limit 1").fetchone()
        version, stamp = con.execute("select snapshot_id,snapshot_time from ducklake_snapshots('lake') "
                                     "order by snapshot_id desc limit 1").fetchone()
        if (version != actual['version'] or start.date() != date.today() or end.date() != start.date()
                or end.hour >= 9 or abs(stamp.timestamp() - end.timestamp()) > 10
                or abs(log.stat().st_mtime - end.timestamp()) > 10
                or not 0 <= start.timestamp() - (run/'before').stat().st_mtime < 600):
            raise ValueError('Session changed since overnight update')
        candidates = con.execute("""
            WITH latest AS (
                SELECT secid, issuesize FROM lake.stock_refdata WHERE date <= ?
                QUALIFY row_number() OVER (PARTITION BY secid ORDER BY date DESC) = 1
            )
            SELECT b.secid, b.issuesize FROM lake.bonds_securities b JOIN latest r ON r.secid=b.secid
            WHERE r.issuesize > 0 AND b.issuesize IS DISTINCT FROM r.issuesize
        """, [date.today()]).fetchall()
    if len(candidates) != 1 or candidates[0][0] != secid:
        raise ValueError('Unexpected divergent securities')
    with iss.make_session() as session:
        size = float(iss.security_description(secid, session=session)['ISSUESIZE'])
        if size <= 0 or size != candidates[0][1] or not history._board_confirms_size(secid, size, session):
            raise ValueError('Stored amount not confirmed by both sources')
    return dict(reason='bond_size', original_status=status, security=secid,
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                checked_at=datetime.now().astimezone().isoformat())
