"""Compare two owner-only shadow exports. Never publish or mark a run accepted."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def normalized(rows):
    for row in rows:
        if row[0] == 'perpetual_parameter_changed':
            row[2] = re.sub(r'; observed=\d{4}-\d\d-\d\d [0-9:.]+\+03:00; not effective date$',
                            '; observed=<timestamp>; not effective date', row[2])


def load(folder):
    result = json.loads((folder/'comparison.json').read_bytes())
    raw_digest = hashlib.sha256((folder/'mxi.html').read_bytes()).hexdigest()
    if raw_digest != result.pop('mxi_report'):
        raise ValueError('MXI report changed')
    export = folder/'financial-shadow'
    pointer = json.loads((export/'latest.json').read_bytes())
    digest = pointer['sha256']
    if not re.fullmatch('[a-f0-9]{64}', digest) or pointer['result_ref'] != f'result-{digest}.json':
        raise ValueError('Bad result pointer')
    raw = (export/pointer['result_ref']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Control Center hash mismatch')
    doc = json.loads(raw)
    if doc['source_id'] != 'financial_analytics_shadow' or len(doc['records']) != 6:
        raise ValueError('Unexpected source or project count')
    if len({r['project_id'] for r in doc['records']}) != 6:
        raise ValueError('Repeated project ID')
    started = result.pop('nightly')
    normalized(result['qc'])
    del doc['generated_at']
    for record in doc['records']:
        del record['observed_at']
        if record['name'] in ('moexutils', 'moex-data'):
            detail = record['details']
            if detail['shadow_run'].pop('start') != started:
                raise ValueError('Wrong run')
            del detail['shadow_run']['end'], detail['lake']['snapshot_at']
            del detail['lake']['latest_quality']['checked_at']
            normalized(detail['shadow_qc']['findings'])
            if detail['shadow_qc']['findings'] != result['qc']:
                raise ValueError('QC mismatch')
    return started, digest, (doc, result)


def compare(first, second):
    a, left, one = load(first)
    b, right, two = load(second)
    if a == b or left == right or one != two:
        raise ValueError('Not distinct or differing shadow outputs')
    return dict(exports=[left, right], runs=[a, b], snapshot=one[1]['snapshot'],
                findings=len(one[1]['qc']), mxi_session=one[1]['mxi']['session'],
                same_session=True, production_approved=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second)))
