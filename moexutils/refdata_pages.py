"""Narrow reconciliation of the reviewed Reference Data cursor anomaly.

Generic ISS pagination stays strict. This endpoint started advertising 14 more
rows than it serves on 2026-11-30. Accept only that exact discrepancy after a
second, overlapping enumeration. This verifies the public response, not the
existence/content of the 14 advertised but unavailable records.
"""
import datetime as dt
import gzip
import hashlib
import json
import logging
from pathlib import Path
import uuid

import polars as pl
from . import iss, lake

URL=f'{iss.ISS_URL}/referencedata/engines/stock/markets/all/securities.json'
REVIEWED_FROM=dt.date(2026,11,30)
REVIEWED_DIFFERENCE=14


class Capture:
    def __init__(self, session):
        self.session=session
        self.responses=[]

    def get(self,url,params):
        response=self.session.get(url,params=params)
        response.raise_for_status()
        self.responses.append({'params':params,'response':response.json()})
        return response


def fetch(day,session,max_pages=100,*,audit_root=None):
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
        data=item['response'];block=data['securities'];cursor=data['securities.cursor']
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
    secid=columns.index('secid');tradedate=columns.index('tradedate')
    if any(not row[secid] or row[tradedate]!=str(day) for row in rows):
        raise ValueError('Reference Data: missing identity or wrong effective date')
    if len({row[secid] for row in rows})!=len(rows):
        raise ValueError('Reference Data: duplicate security identity')
    offsets=[0,*range(500,len(rows),1000),len(rows)]
    if len(offsets)>max_pages:
        raise ValueError('Reference Data: reconciliation exceeds page budget')
    for offset in offsets:
        capture.get(URL,{'date':str(day),'start':offset})
        _,part,_=page(capture.responses[-1],offset,columns,total)
        if part!=rows[offset:offset+1000]:
            raise ValueError('Reference Data: overlapping reads disagree; refusing incomplete snapshot')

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
        'checked_at':dt.datetime.now(dt.timezone.utc).isoformat()}
    (target/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    logging.getLogger('moexutils').warning(
        '[SOURCE] Reference Data %s: verified public response %s rows; TOTAL=%s differs by 14; audit=%s',
        day,len(rows),total,target)
    return iss.to_frame({'columns':columns,'data':rows,'metadata':metadata})
