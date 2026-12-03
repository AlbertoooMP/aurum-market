import numpy as np
import pytest
from aurum_market.data import (load_catalog,verify_manifest,record,batches,events,expected_state,event_kind,payload,read,text_for)
from aurum_market.baseline import BM25
from aurum_market.embeddings import cache_key,validate_vectors
from aurum_market.evaluation import (ranking_metrics,ann_recall,validate_search,validate_duplicates,qrels,evaluate_rankings)
from aurum_market.duplicates import calibrate,decisions
from aurum_market.search import Search
from aurum_market.database import apply_mutations
from types import SimpleNamespace

@pytest.fixture(scope='module')
def catalog(): return load_catalog()

def test_manifest(): assert len(verify_manifest())==9

def test_catalog(catalog):
    assert len(catalog)==15000 and len({r['record_id'] for r in catalog})==15000
    assert len({r['product_id'] for r in catalog})==15000
    assert {r['record_id'] for r in load_catalog(True)}<={r['record_id'] for r in catalog}

def test_id_rejection(catalog):
    with pytest.raises(ValueError): record({**catalog[0],'record_id':'invalid'})

def test_null_and_text(catalog):
    assert text_for({'title':'t','text':''},'text')=='t'
    assert record({**catalog[0],'brand':None})['brand']==''
    assert payload(catalog[0])['metadata']['active'] is True

def test_batching():
    assert list(batches(list(range(5)),2))==[[0,1],[2,3],[4]]
    with pytest.raises(ValueError): list(batches([1],0))

def test_events_expected(catalog):
    e=events(); ids={r['record_id'] for r in catalog}
    assert [sum(event_kind(r,ids)==k for r in e) for k in ('insert','update','delete')]==[8,8,8]
    state=expected_state(catalog,e); assert len(state)==15000
    assert expected_state(list(state.values()),e)==state
    for r in e:
        if r['operation']=='DELETE': assert r['record_id'] not in state
        else: assert state[r['record_id']]==record(r)

def test_bm25():
    rows=[{'product_id':'a','text':'taladro batería'},{'product_id':'b','text':'zapatillas running'}]
    assert BM25(rows).search('taladro')[0][0]=='a'

def test_vectors():
    assert validate_vectors([[1,0],[0,1]],2,2).dtype==np.float32
    with pytest.raises(ValueError): validate_vectors([[2,0]],1,2)

def test_cache():
    a=[{'record_id':'1'}]; assert cache_key(a,['a'],'title',{})!=cache_key(a,['b'],'title',{})
    assert cache_key(a,['a'],'title',{})!=cache_key(a,['a'],'text',{})

def test_ranking_metrics():
    m=ranking_metrics(['b','a'],{'a':'E','b':'I','c':'S'}); assert m['recall_at_10']==.5 and m['mrr_at_10']==.5 and 0<m['ndcg_at_10']<1
    assert ranking_metrics(['a','c'],{'a':'E','c':'S'})['ndcg_at_10']==1
    assert ann_recall(['a','b'],['b','c'],2)==.5

def test_qrels(catalog):
    labels=qrels(read('relevancias_desarrollo.csv')); assert len(labels)==8
    assert set(p for l in labels.values() for p in l)<={r['product_id'] for r in catalog}

def test_search_contract():
    rows=[{'evaluation_id':'q','rank':i+1,'product_id':str(i),'score':1-i*.01} for i in range(10)]
    assert len(validate_search(rows,['q'],set(map(str,range(10)))))==10
    rows[1]['product_id']='0'
    with pytest.raises(ValueError): validate_search(rows,['q'],set(map(str,range(10))))

def test_duplicate_contract():
    rows=[{'incoming_id':'a','predicted_duplicate':'false','matched_product_id':'','score':.3}]
    assert len(validate_duplicates(rows,['a'],{'p'}))==1
    rows[0]['matched_product_id']='p'
    with pytest.raises(ValueError): validate_duplicates(rows,['a'],{'p'})

def test_calibration():
    truth=[{'incoming_id':'a','is_duplicate':True,'reference_product_id':'p'},{'incoming_id':'b','is_duplicate':False,'reference_product_id':''}]
    c=[{'incoming_id':'a','candidate_product_id':'p','score':.9},{'incoming_id':'b','candidate_product_id':'p','score':.5}]
    tau,m,_=calibrate(truth,c); assert m['f1']==1 and m['correct_candidates']==1 and .5<tau<=.9
    assert decisions(c,tau)[1]['matched_product_id']==''

class FakeDB:
    """Doble de pruebas, no es Qdrant. Comprueba lógica de eventos y filtros."""
    def __init__(self): self.points={}; self.config={'database':{'visibility_timeout_seconds':.1}}; self.last_brand=None
    def ensure(self,name): pass
    def count(self,name): return len(self.points)
    def upsert(self,name,rows,vectors):
        for r,v in zip(rows,vectors): self.points[r['record_id']]=SimpleNamespace(id=r['record_id'],payload=payload(r),vector=v)
    def delete_ids(self,name,ids):
        for i in ids: self.points.pop(i,None)
    def wait_ready(self,name,expected): assert len(self.points)==expected
    def verify_state(self,name,expected): assert {i:p.payload for i,p in self.points.items()}=={i:payload(r) for i,r in expected.items()}
    def fetch(self,name,ids,with_vectors=False): return [self.points[i] for i in ids if i in self.points]
    def query(self,name,vector,k=10,brand=None,ef=128,exact=False,only_id=None):
        self.last_brand=brand
        p=[p for p in self.points.values() if (brand is None or p.payload['metadata']['brand']==brand) and (only_id is None or p.id==only_id)]
        return sorted([{**x.payload['metadata'],'score':float(x.vector@vector)} for x in p],key=lambda x:-x['score'])[:k]
class FakeEmbedder:
    def encode(self,texts,role='query'): return np.array([[1.,0.] for _ in texts],dtype=np.float32)
    def documents(self,rows,field): return self.encode(rows)

def test_filter_and_empty(catalog):
    db=FakeDB(); s=Search(db,FakeEmbedder(),'test',128); assert s.search('test')==[]
    db.upsert('test',catalog[:2],FakeEmbedder().documents(catalog[:2],'text'))
    brand=catalog[0]['brand']; h=s.search('test',brand=brand); assert db.last_brand==brand and all(x['brand']==brand for x in h)
    assert s.search('test',brand='marca inexistente')==[]

def test_mutations_logic(catalog):
    # Usa los 16 IDs de actualización/baja reales, más un producto no afectado.
    e=events(); ids={r['record_id'] for r in e}; rows=[r for r in catalog if r['record_id'] in ids]; rows.append(next(r for r in catalog if r['record_id'] not in ids))
    db=FakeDB(); em=FakeEmbedder(); m=apply_mutations(db,'test',rows,em.documents(rows,'title'),e,em,'title',128)
    assert m['idempotent'] and m['state_verified'] and len(m['events'])==48 and m['final_count']==len(rows)
