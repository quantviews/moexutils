"""Narrow reconciliation of the reviewed Reference Data cursor anomaly.

Generic ISS pagination stays strict. This endpoint started advertising 14 more
rows than it serves on 2026-11-30. Accept only that exact discrepancy after a
second, overlapping enumeration. This verifies the public response, not the
existence/content of the 14 advertised but unavailable records.
"""
import datetime as dt
import gzip
import html
import re
import hashlib
import json
import logging
from pathlib import Path
import uuid
import time

from . import iss, lake

URL=f'{iss.ISS_URL}/referencedata/engines/stock/markets/all/securities.json'
REVIEWED_FROM=dt.date(2026,11,30)
REVIEWED_DIFFERENCE=14


class AccessRestricted(PermissionError):
    """The upstream explicitly requires an entitlement."""


class InvalidResponse(ValueError):
    """A transient response that cannot be parsed as an ISS page."""


class Capture:
    def __init__(self, session):
        self.session=session
        self.responses=[]

    def get(self,url,params):
        response=self.session.get(url,params=params)
        status = getattr(response, 'status_code', 200)
        context = f"Reference Data {params['date']} offset={params['start']} HTTP {status}"
        if status in (401, 403):
            raise AccessRestricted(f'{context}: access denied')
        response.raise_for_status()
        try:
            body = response.json()
        except ValueError:
            # ISS sometimes returns a bilingual subscription notice with HTTP 200.
            # Do not log response content, request headers, cookies or redirects.
            content = getattr(response, 'content', b'')[:65536].decode('utf8', errors='replace').lower()
            content = ' '.join(html.unescape(re.sub('<[^>]*>', ' ', content)).split())
            if 'only to subscribers' in content or 'только подписчикам' in content:
                raise AccessRestricted(f'{context}: subscription required') from None
            raise InvalidResponse(f'{context}: invalid JSON') from None
        if not isinstance(body, dict) or not isinstance(body.get('securities'), dict):
            raise ValueError(f'{context}: отсутствует или поврежден блок securities')
        self.responses.append({'params':params,'response':body})
        return response


def _verified_revision(day, columns, rows, passes, read):
    """Reassemble both observed ISS revisions, checking each twice in full."""
    stamp = columns.index('updatetime')
    interest = columns.index('accruedint')
    versions = {}
    seen = {}

    def observe(offset, part):
        baseline = rows[offset:offset+1000]
        if len(part) != len(baseline) or not part:
            raise ValueError('Reference Data: inconsistent page length')
        time = part[0][stamp]
        if not isinstance(time, str) or any(row[stamp] != time for row in part):
            raise ValueError('Reference Data: mixed page timestamps')
        if time not in versions:
            parsed = dt.datetime.strptime(time, '%Y-%m-%d %H:%M:%S')
            if parsed.date() != day or len(versions) >= 2:
                raise ValueError('Reference Data: unexpected revision')
            versions[time] = {}
        for i, (row, base) in enumerate(zip(part, baseline), offset):
            if any(x != y for j, (x, y) in enumerate(zip(row, base)) if j not in (stamp, interest)):
                raise ValueError('Reference Data: cross-revision field change')
            if versions[time].setdefault(i, row) != row:
                raise ValueError('Reference Data: conflicting rows within revision')
        key = offset, time
        seen[key] = seen.get(key, 0) + 1

    required = {}
    for offset, part in passes:
        observe(offset, part)
        required[offset] = required.get(offset, 0) + 1
    times = sorted(versions)
    if (len(times) != 2 or
            dt.datetime.fromisoformat(times[1]) - dt.datetime.fromisoformat(times[0]) != dt.timedelta(seconds=1)):
        raise ValueError('Reference Data: unreviewed revision interval')
    for offset, count in required.items():
        # Offset zero occurs in both enumerations. Never reuse a single response.
        while any(seen.get((offset, time), 0) < count for time in times):
            observe(offset, read(offset))
    older, newer = ([versions[t][i] for i in range(len(rows))] for t in times)
    return newer, dict(verified_revisions=times, selected_revision=times[1],
                       accruedint_differences=sum(a[interest] != b[interest] for a, b in zip(older, newer)))


def fetch(day,session,max_pages=100,*,audit_root=None):
    return retry_invalid(_fetch_once, day, session, max_pages, audit_root=audit_root)


def retry_invalid(operation, *args, **kwargs):
    # Restart the entire day so a retry never splices pages from different reads.
    for delay in (2, 10, None):
        try:
            return operation(*args, **kwargs)
        except InvalidResponse as exc:
            if delay is None:
                raise
            logging.getLogger('moexutils').warning('[SOURCE] %s; retry in %ss', exc, delay)
            time.sleep(delay)


def _fetch_once(day, session, max_pages, *, audit_root):
    day=dt.date.fromisoformat(str(day))
    capture=Capture(session)
    try:
        return iss.fetch_pages(URL,'securities',{'date':str(day)},capture,max_pages)
    except ValueError as error:
        original_error=error
        if not str(error).startswith('ISS: неполная выдача securities:') or day<REVIEWED_FROM:
            raise

    metadata=capture.responses[0]['response']['securities'].get('metadata',{})

    def page(item,offset,columns=None,total=None):
        data=item['response']
        block=data['securities']
        cursor=data['securities.cursor']
        if len(cursor['data'])!=1:
            raise ValueError('Reference Data: invalid reconciliation cursor')
        fields=dict(zip(cursor['columns'],cursor['data'][0]))
        if any(type(fields.get(k)) is not int for k in ('INDEX','TOTAL','PAGESIZE')):
            raise ValueError('Reference Data: noninteger cursor')
        if fields['INDEX']!=offset or fields['PAGESIZE']!=1000 or fields['TOTAL']<0:
            raise ValueError('Reference Data: unexpected cursor geometry')
        if total is not None and fields['TOTAL']!=total:
            raise ValueError('Reference Data: changing TOTAL')
        cols,rows=block['columns'],block['data']
        if block.get('metadata',{})!=metadata:
            raise ValueError('Reference Data: changed field metadata')
        if (columns is not None and cols!=columns) or not isinstance(rows,list) or len(rows)>1000:
            raise ValueError('Reference Data: changed schema/page size')
        if any(not isinstance(row,list) or len(row)!=len(cols) for row in rows):
            raise ValueError('Reference Data: malformed row')
        return cols,rows,fields['TOTAL']

    columns,_,total=page(capture.responses[0],0)
    rows=[]
    for i,item in enumerate(capture.responses):
        _,part,_=page(item,len(rows),columns,total)
        if i<len(capture.responses)-2 and len(part)!=1000:
            raise original_error
        rows.extend(part)
    if (capture.responses[-1]['response']['securities']['data'] or
            len(rows)<1000 or total-len(rows)!=REVIEWED_DIFFERENCE):
        raise original_error
    secid=columns.index('secid')
    tradedate=columns.index('tradedate')
    if any(not row[secid] or row[tradedate]!=str(day) for row in rows):
        raise ValueError('Reference Data: missing identity or wrong effective date')
    if len({row[secid] for row in rows})!=len(rows):
        raise ValueError('Reference Data: duplicate security identity')
    offsets=[0,*range(500,len(rows),1000),len(rows)]
    if len(offsets)>max_pages:
        raise ValueError('Reference Data: reconciliation exceeds page budget')
    def read(offset):
        if len(capture.responses) >= max_pages:
            raise ValueError('Reference Data: reconciliation exceeds page budget')
        capture.get(URL,{'date':str(day),'start':offset})
        _,part,_=page(capture.responses[-1],offset,columns,total)
        return part

    cross = [(offset, read(offset)) for offset in offsets]
    revision = {}
    mixed = 'updatetime' in columns and len({r[columns.index('updatetime')] for r in rows}) > 1
    if mixed or any(part != rows[offset:offset+1000] for offset, part in cross):
        if cross[-1][1] or not {'updatetime', 'accruedint'} <= set(columns):
            raise ValueError('Reference Data: overlapping reads disagree; refusing incomplete snapshot')
        primary = [(i, rows[i:i+1000]) for i in range(0, len(rows), 1000)]
        rows, revision = _verified_revision(day, columns, rows, primary + cross[:-1], read)
        if read(len(rows)):
            raise ValueError('Reference Data: changed terminal page')

    root=Path(audit_root) if audit_root is not None else Path(lake.DATA_ROOT)/'reports/refdata-pagination'
    target=root/f'{day}-{uuid.uuid4().hex}'
    target.mkdir(parents=True,exist_ok=False)
    payload=json.dumps(capture.responses,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    with gzip.open(target/'responses.json.gz','wb') as stream:
        stream.write(payload)
    report={'date':str(day),'url':URL,'advertised_total':total,'received_rows':len(rows),
        'difference':total-len(rows),'status':'reviewed_total_mismatch',
        'public_response_verified':True,'advertised_count_reconciled':False,
        'verification_offsets':offsets,'response_sha256':hashlib.sha256(payload).hexdigest(),
        'requests':len(capture.responses), **revision,
        'checked_at':dt.datetime.now(dt.timezone.utc).isoformat()}
    (target/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    logging.getLogger('moexutils').warning(
        '[SOURCE] Reference Data %s: verified public response %s rows; TOTAL=%s differs by 14; audit=%s',
        day,len(rows),total,target)
    return iss.to_frame({'columns':columns,'data':rows,'metadata':metadata})
