"""Métricas y contratos de resultados."""
import json,time,platform,os
from pathlib import Path
import importlib.metadata as md
import numpy as np
import pandas as pd
from .data import boolean
GAINS={'E':3,'S':2,'C':1,'I':0}
SEARCH_COLUMNS=['evaluation_id','rank','product_id','score']
DUP_COLUMNS=['incoming_id','predicted_duplicate','matched_product_id','score']

def json_write(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def qrels(frame):
    out={}
    for r in frame.to_dict('records'):
        if GAINS[r['esci_label']]!=r['relevance']: raise ValueError('Relevancia ESCI inconsistente')
        out.setdefault(int(r['query_id']),{})[r['product_id']]=r['esci_label']
    return out

def ranking_metrics(ids,labels,relevant=('E','S'),k=10):
    ids=list(ids)[:k]
    if len(set(ids))!=len(ids): raise ValueError('Ranking con duplicados')
    def dcg(g): return sum((2**v-1)/np.log2(i+2) for i,v in enumerate(g))
    ideal=dcg(sorted((GAINS[l] for l in labels.values()),reverse=True)[:k])
    rel={p for p,l in labels.items() if l in relevant}; hits=[i+1 for i,p in enumerate(ids) if p in rel]
    return {'ndcg_at_10':float(dcg([GAINS[labels.get(p,'I')] for p in ids])/ideal if ideal else 0), 'recall_at_10':len(hits)/len(rel) if rel else 0.,'mrr_at_10':1/hits[0] if hits else 0.}

def evaluate_rankings(queries,rankings,labels,relevant):
    per=[{'query_id':int(q['query_id']),**ranking_metrics([p for p,s in r],labels[int(q['query_id'])],relevant)} for q,r in zip(queries,rankings,strict=True)]
    return {key:float(np.mean([p[key] for p in per])) for key in ('ndcg_at_10','recall_at_10','mrr_at_10')},per

def ann_recall(exact,approx,k=10):
    return len(set(exact[:k])&set(approx[:k]))/min(k,len(exact)) if exact else 0.

def latency(fn,inputs,warmup,repetitions):
    if not inputs or repetitions<1: raise ValueError('Benchmark vacío')
    for i in range(warmup): fn(inputs[i%len(inputs)])
    times=[]
    for _ in range(repetitions):
        for item in inputs:
            t=time.perf_counter(); fn(item); times.append((time.perf_counter()-t)*1000)
    return {'latency_p50_ms':float(np.percentile(times,50)),'latency_p95_ms':float(np.percentile(times,95)),'n_measurements':len(times),'warmup':warmup,'repetitions_per_query':repetitions}

def environment():
    packages={}
    for name in ['numpy','pandas','scikit-learn','faiss-cpu','qdrant-client','sentence-transformers','torch']:
        try: packages[name]=md.version(name)
        except md.PackageNotFoundError: packages[name]=None
    return {'platform':platform.platform(),'python':platform.python_version(),'processor':platform.processor() or platform.machine(),'logical_cpus':os.cpu_count(),'packages':packages,'faiss_threads':1}

def validate_search(rows,query_ids,product_ids):
    df=pd.DataFrame(rows,columns=SEARCH_COLUMNS)
    if len(df)!=10*len(query_ids) or set(df.evaluation_id)!=set(query_ids): raise ValueError('Número/IDs de consultas incorrectos')
    for _,g in df.groupby('evaluation_id'):
        if g['rank'].tolist()!=list(range(1,11)) or g.product_id.nunique()!=10 or not set(g.product_id)<=product_ids: raise ValueError('Ranking inválido')
        if not np.isfinite(g.score.astype(float)).all() or any(np.diff(g.score.astype(float))>1e-6): raise ValueError('Score inválido o desordenado')
    return df

def validate_duplicates(rows,incoming_ids,product_ids):
    df=pd.DataFrame(rows,columns=DUP_COLUMNS)
    if len(df)!=len(incoming_ids) or df.incoming_id.nunique()!=len(incoming_ids) or set(df.incoming_id)!=set(incoming_ids): raise ValueError('IDs de altas inválidos')
    for r in df.to_dict('records'):
        if r['predicted_duplicate'] not in ('true','false') or not np.isfinite(float(r['score'])): raise ValueError('Decisión inválida')
        if (boolean(r['predicted_duplicate']) and r['matched_product_id'] not in product_ids) or (not boolean(r['predicted_duplicate']) and r['matched_product_id']!=''): raise ValueError('Candidato inválido')
    return df

def error_cases(queries,exact,approx,labels,filters,mutations,duplicate_metrics):
    cases=[]
    for q,e,a in zip(queries,exact,approx,strict=True):
        labs=labels[int(q['query_id'])]; ei=[p for p,s in e]; ai=[p for p,s in a]
        wrong=[p for p in ei if labs.get(p)=='I']; missed=[p for p in ei if p not in ai]
        if wrong: cases.append({'type':'representation','query':q['query_text'],'product_id':wrong[0],'evidence':'Producto etiquetado I en top-10 exacto; el índice no es la causa.'})
        if missed: cases.append({'type':'index','query':q['query_text'],'product_id':missed[0],'evidence':'ID presente en top-10 exacto y ausente en ANN; revisar empates y scores.'})
        if not wrong:
            missing=next((p for p in labs if labs[p]=='E' and p not in ei),None)
            if missing: cases.append({'type':'representation','query':q['query_text'],'product_id':missing,'evidence':'Producto E fuera del top-10 exacto; revisar representación y texto; no atribuible a ANN.'})
    for f in filters:
        if f['excluded_global_ids']: cases.append({'type':'data_or_filter','query':f['query_text'],'product_id':f['excluded_global_ids'][0],'evidence':f'El filtro nativo de marca {f["brand"]} excluye este candidato global (restricción intencionada, no necesariamente fallo).'})
    for e in duplicate_metrics['errors']:
        cases.append({'type':'duplicate_rule','product_id':e['matched_product_id'] or e.get('reference_product_id',''),'evidence':f'{e["incoming_id"]}: {e["type"]}, score={e["score"]:.5f}; revisar candidato y umbral.'})
    return {'cases':cases,'index_misses_observed':sum(c['type']=='index' for c in cases),'persistence_failures_observed':False if mutations['state_verified'] else None,'note':'No se atribuye un fallo de consistencia si todas las escrituras verificadas fueron visibles. Las exclusiones intencionadas no se cuentan como fallos.'}
