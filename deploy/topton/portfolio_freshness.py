"""Read-only evidence by source. No holdings, valuations, publication or notifications."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def assess(workspace, period, checked):
    dates = {'tbank': [], 'vtb': []}
    statements = 0
    accounts = set()
    for key in ('positions', 'statement_imports'):
        for row in workspace[key]:
            stamp = datetime.fromisoformat(row['as_of'])
            if stamp.tzinfo is None or stamp > checked:
                raise ValueError('Unverified position timestamp')
            day = stamp.astimezone(ZoneInfo('Europe/Moscow')).date().isoformat()
            dates.setdefault(row['broker'], []).append(day)
            if key == 'statement_imports' and row['broker'] == 'vtb':
                statements += 1
                account = row.get('account_key')
                if isinstance(account, str) and account.strip():
                    accounts.add(account.strip())
    result = {}
    for broker, days in dates.items():
        current = bool(days) and set(days) == {period}
        if broker == 'vtb':
            current = current and statements == len(accounts) == 3
        result[broker] = dict(oldest=min(days, default=None), newest=max(days, default=None),
                              matches_market_date=current)
    return dict(period=period, sources=result, vtb_statements=statements,
                all_sources_aligned=all(r['matches_market_date'] for r in result.values()))


def main():
    from session_shadow import validate_private, read, require, FILES, ROOT
    ops = Path('/data/moex/ops')
    selected = read(ROOT / 'latest.json')
    private = ROOT / selected['version']
    validate_private(private)
    market = read(ops / 'refresh.json')
    backup = read(ops / 'published.json')
    require(backup['version'] == market['snapshot'] and backup['fingerprint'] == market['fingerprint']
            and not (ops / 'refresh.pending').exists(), 'Market release incomplete')
    checked = datetime.now(ZoneInfo('Europe/Moscow'))
    doc = assess(read(private / FILES[1]), market['periods']['stocks_adjusted'], checked)
    validate_private(private)
    require(selected == read(ROOT / 'latest.json') and market == read(ops / 'refresh.json'),
            'Release changed during audit')
    doc.update(checked_at=checked.isoformat(), private_version=private.name,
               snapshot=market['snapshot'], market_quality=market['status'])
    print(json.dumps(doc))
    return 0 if doc['all_sources_aligned'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
