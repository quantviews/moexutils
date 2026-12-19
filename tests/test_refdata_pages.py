import json
from datetime import date
import pytest
import polars as pl
from moexutils import refdata_pages


class Response:
    def __init__(self,data):self.data=data
    def json(self):return self.data
    def raise_for_status(self):pass


class Session:
    def __init__(self,delta=14,change=None,day='2026-11-30'):
        self.rows=[[day,f'S{i:04}',100.] for i in range(1100)]
        self.delta=delta
        self.change=change
        self.zero_reads=0

    def get(self,url,params):
        start=params['start']
        self.zero_reads+=start==0
        rows=[x.copy() for x in self.rows[start:start+1000]]
        if self.change=='interior' and start==0:
            rows=rows[:500]
        if self.change=='duplicate' and start==0:
            rows[1][1]=rows[0][1]
        if self.change=='drift' and self.zero_reads>1 and rows:
            rows[0][2]=200.
        total=len(self.rows)+self.delta+(1 if self.change=='total' and start else 0)
        return Response({'securities':{'columns':['tradedate','secid','issuesize'],'data':rows},
            'securities.cursor':{'columns':['INDEX','TOTAL','PAGESIZE'],'data':[[start,total,1000]]}})


def test_complete_count_uses_normal_strict_path(tmp_path):
    frame=refdata_pages.fetch(date(2026,11,30),Session(0),audit_root=tmp_path)
    assert frame.height==1100
    assert not list(tmp_path.iterdir())


class Alternating(Session):
    def __init__(self, defect=None):
        super().__init__(day='2026-12-18')
        self.calls = {}
        self.defect = defect

    def get(self, url, params):
        response = super().get(url, params)
        block = response.data['securities']
        block['columns'] += ['updatetime', 'accruedint']
        offset = params['start']
        n = self.calls.get(offset, 0)
        self.calls[offset] = n + 1
        version = (n + int(offset == 1000)) % 2
        if self.defect == 'missing' and offset:
            version = 0
        for row in block['data']:
            row.extend([f'2026-12-18 04:05:0{1+version}', float(version)])
        if block['data'] and offset == 0:
            first = block['data'][0]
            if self.defect == 'field' and version:
                first[2] += 1
            if self.defect == 'interest' and n >= 2:
                first[-1] += 1
            if self.defect == 'mixed':
                first[-2] = '2026-12-18 04:05:03'
        return response


def test_rebuilds_both_revisions_before_selecting_latest(tmp_path):
    frame = refdata_pages.fetch('2026-12-18', Alternating(), audit_root=tmp_path)
    assert frame.height == 1100 and frame['accruedint'].to_list() == [1.] * 1100
    audit = json.loads(next(tmp_path.glob('*/audit.json')).read_bytes())
    assert audit['selected_revision'] == '2026-12-18 04:05:02'
    assert audit['accruedint_differences'] == 1100


@pytest.mark.parametrize('defect', ['field', 'interest', 'mixed', 'missing'])
def test_rejects_unverified_revision(tmp_path, defect):
    with pytest.raises(ValueError):
        refdata_pages.fetch('2026-12-18', Alternating(defect), max_pages=16, audit_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_reviewed_gap_requires_overlapping_reads_and_keeps_source_audit(tmp_path):
    session=Session()
    frame=refdata_pages.fetch(date(2026,11,30),session,audit_root=tmp_path)
    assert frame.height==1100 and session.zero_reads==2
    receipt=json.loads(next(tmp_path.glob('*/audit.json')).read_text())
    assert receipt['received_rows']==1100 and receipt['advertised_total']==1114
    assert receipt['verification_offsets']==[0,500,1100]
    assert receipt['public_response_verified'] and not receipt['advertised_count_reconciled']
    assert next(tmp_path.glob('*/responses.json.gz')).stat().st_size>0


def test_preserves_iss_types_for_entirely_null_fields(tmp_path):
    class WithMetadata(Session):
        def get(self,url,params):
            response=super().get(url,params)
            block=response.data['securities']
            block['columns'].append('tradestatus')
            block['metadata']={'tradestatus':{'type':'string'}}
            for row in block['data']:
                row.append(None)
            return response
    result=refdata_pages.fetch(date(2026,11,30),WithMetadata(),audit_root=tmp_path)
    assert result.schema['tradestatus']==pl.String


@pytest.mark.parametrize('delta,change,day',[
    (13,None,'2026-11-30'),(15,None,'2026-11-30'),(14,None,'2026-11-27'),
    (14,'drift','2026-11-30'),(14,'total','2026-11-30'),
    (14,'interior','2026-11-30'),(14,'duplicate','2026-11-30')])
def test_unreviewed_or_unstable_response_is_not_accepted(tmp_path,delta,change,day):
    with pytest.raises(ValueError):
        refdata_pages.fetch(date.fromisoformat(day),Session(delta,change,day),audit_root=tmp_path)
    assert not list(tmp_path.iterdir())
