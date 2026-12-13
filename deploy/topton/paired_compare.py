"""Compare complete live-run evidence without assuming that snapshot IDs imply equality."""
import json
from pathlib import Path
import re
import sys


def normalized(findings):
    # Parameter observations are made at different times on the two machines.
    return sorted((check, item, re.sub(r'; observed=[^;]+;', ';', detail)
                   if check == 'perpetual_parameter_changed' else detail)
                  for check, item, detail in findings)


def compare(left, right, wa, ta):
    if left['duckdb'] != right['duckdb'] or left['tables'].keys() != right['tables'].keys():
        raise ValueError('Different DuckDB version or table inventory')
    changed = sorted(k for k in left['tables'] if left['tables'][k] != right['tables'][k])
    observed = [k for k in changed if k in left['market'] and left['market'][k] == right['market'].get(k)]
    unexpected = sorted(set(changed) - set(observed) - {'quality_log', 'update_runs'})
    checks = {
        'versions': left['version'] == right['version'] and left['snapshots'] == right['snapshots'],
        'pinned_stocks': bool(wa['pins']) and left['pins'] == right['pins'] and wa['pins'] == ta['pins']
                         and set(wa['pins']) == set(map(str, left['pins'])),
        'quality': normalized(wa['findings']) == normalized(ta['findings'])
                   and wa['issues'] == ta['issues'] == len(wa['findings'])
                   and wa['status'] == ta['status'] and wa['status'] in ('ok', 'issues')
                   and not wa['warnings'] and not ta['warnings'],
        'funding': sorted(wa['funding']) == sorted(ta['funding']),
        'coverage': wa['markets'] == ta['markets'],
        'market_tables': not unexpected,
    }
    return dict(passed=all(checks.values()), checks=checks, exact=len(left['tables'])-len(changed),
                observed_only=observed, review=unexpected, version=[left['version'],right['version']],
                seconds=[wa['seconds'],ta['seconds']], issues=[wa['issues'],ta['issues']])


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    result = compare(*(json.loads((folder/file).read_bytes())
                       for file in ('after.json','topton.json','audit.json','topton-audit.json')))
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['passed'] else 1)
