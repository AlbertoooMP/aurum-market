"""Recorrido principal. uv run python main.py --help"""
import argparse,os,time,json
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
from dotenv import load_dotenv
from aurum_market.data import ROOT,load_catalog,verify_manifest,read,events
from aurum_market.embeddings import Embedder
from aurum_market.baseline import BM25,ExactIndex
from aurum_market.database import Database,apply_mutations
from aurum_market.search import Search
from aurum_market.duplicates import candidates,calibrate,decisions
from aurum_market.evaluation import qrels,evaluate_rankings,ann_recall,latency,environment,json_write,validate_search,validate_duplicates,error_cases
CACHE=ROOT/'.cache'

def run(args):
    started=time.perf_counter(); load_dotenv(ROOT/'.env'); cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    output=ROOT/'outputs'/('sample' if args.sample else 'baseline' if args.baseline_only else 'final'); output.mkdir(parents=True,exist_ok=True)
    if args.cleanup:
        db=Database(os.getenv('QDRANT_URL','http://127.0.0.1:6333'),os.getenv('QDRANT_API_KEY'),cfg,cfg['embeddings']['dimension'],CACHE)
        print('Colecciones eliminadas:',db.cleanup()); return
    if not args.sample and not args.baseline_only:
        json_write(output/'execution_status.json',{'status':'running_or_incomplete'})
    print('1. Validación de datos',flush=True)
    checks=verify_manifest(); rows=load_catalog(args.sample); product_ids={r['product_id'] for r in rows}
    if cfg.get('snapshot_sha256') and cfg['snapshot_sha256']!=checks['catalogo_productos.csv.gz']:
        raise ValueError('Snapshot distinto de la configuración congelada')
    name=cfg['database']['collection']+('_sample' if args.sample else '')
    queries=read('consultas_desarrollo.csv').to_dict('records'); labels=qrels(read('relevancias_desarrollo.csv')); rel=cfg['evaluation']['relevant_labels']
    queries_text=[q['query_text'] for q in queries]; k=10; exp=[]; rankings=[]; per_query=[]
    ev=cfg['evaluation']; warmup=ev['warmup']; reps=ev['repetitions']
    def save_experiment(label,rs,settings,lat,extra=None):
        metrics,per=evaluate_rankings(queries,rs,labels,rel)
        exp.append({'experiment':label,'configuration':settings,**metrics,**lat,**(extra or {})})
        for q,rr,pq in zip(queries,rs,per,strict=True):
            per_query.append({'experiment':label,**pq})
            rankings.extend({'experiment':label,'query_id':q['query_id'],'rank':i,'product_id':p,'score':s} for i,(p,s) in enumerate(rr,1))
        return metrics
    print('2. Baseline BM25',flush=True)
    bm=BM25(rows); bm_results=[bm.search(q) for q in queries_text]
    save_experiment('BM25',bm_results,{'field':'text','k1':1.5,'b':.75,'score':'BM25'},latency(bm.search,queries_text,warmup,reps))
    if args.baseline_only:
        json_write(output/'baseline.json',{'status':'partial_baseline_only','count':len(rows),'verified_files':len(checks),'environment':environment(),'experiment':exp[0],'per_query':per_query,'elapsed_seconds':time.perf_counter()-started})
        pd.DataFrame(rankings).to_csv(output/'rankings.csv',index=False); print('Baseline real guardado:',output); return
    db=Database(os.getenv('QDRANT_URL','http://127.0.0.1:6333'),os.getenv('QDRANT_API_KEY'),cfg,cfg['embeddings']['dimension'],CACHE)
    print('3. E5 y FAISS exacto',flush=True)
    embedder=Embedder(cfg['embeddings']); query_vectors=embedder.encode(queries_text,'query'); vectors_by_field={}; exact_by_field={}; exact_scores={}
    for field in (['text'] if args.sample else cfg['embeddings']['text_fields']):
        vectors=embedder.documents(rows,field,CACHE/'embeddings'); vectors_by_field[field]=vectors
        exact=ExactIndex(rows,vectors); result=[exact.search(v,k) for v in query_vectors]; exact_by_field[field]=result
        exact_scores[field]=save_experiment('E5_'+field,result,{'field':field,'model':cfg['embeddings']['model'],'revision':embedder.revision,'metric':'inner_product_L2','algorithm':'IndexFlatIP'},latency(exact.search,list(query_vectors),warmup,reps))
    field=cfg['embeddings'].get('selected_field') or max(exact_scores,key=lambda f:(exact_scores[f]['ndcg_at_10'],exact_scores[f]['recall_at_10'],exact_scores[f]['mrr_at_10'],f=='title'))
    if args.sample: field='text'
    vectors=vectors_by_field[field]; exact_results=exact_by_field[field]; print('Representación elegida:',field,flush=True)
    print('4. Ingesta Qdrant e idempotencia',flush=True)
    db.ensure(name); ing_start=time.perf_counter(); db.upsert(name,rows,vectors); initial_status=db.wait_ready(name,len(rows),require_index=not args.sample); db.verify_state(name,{r['record_id']:r for r in rows}); db.upsert(name,rows,vectors); index_status=db.wait_ready(name,len(rows),require_index=not args.sample); db.verify_state(name,{r['record_id']:r for r in rows}); ingestion_seconds=time.perf_counter()-ing_start
    if args.sample:
        search=Search(db,embedder,name,cfg['hnsw']['ef_search'][-1])
        f=read('consultas_filtradas.csv').iloc[0]; hits=search.search(f.query_text,brand=f.filter_value)
        assert all(h['brand']==f.filter_value for h in hits)
        json_write(output/'smoke.json',{'count':len(rows),'index':index_status,'field':field,'hits':hits,'experiments':exp,'note':'Muestra de depuración; no evaluable.'}); return
    print('5. Benchmark ANN',flush=True)
    rng=np.random.default_rng(ev['seed']); probe_ids=rng.choice(len(rows),size=min(64,len(rows)),replace=False)
    probes=list(query_vectors)+[vectors[i] for i in probe_ids]; oracle=ExactIndex(rows,vectors); oracle_probes=[oracle.search(v,k) for v in probes]
    benchmark_rows=[]; ann_trials=[]; ann_rankings={}
    for ef in cfg['hnsw']['ef_search']:
        def native(v): return [(p['product_id'],p['score']) for p in db.query(name,v,k=k,ef=ef)]
        found=[native(v) for v in probes]; ann_rankings[ef]=found[:len(queries)]
        recall=float(np.mean([ann_recall([p for p,s in e],[p for p,s in a]) for e,a in zip(oracle_probes,found,strict=True)]))
        lat=latency(native,probes,warmup,reps); m=save_experiment(f'Qdrant_ef{ef}',ann_rankings[ef],{'field':field,'algorithm':'HNSW','m':cfg['hnsw']['m'],'ef_construct':cfg['hnsw']['ef_construct'],'ef':ef,'exact':False,'metric':'cosine'},lat,{'ann_recall_at_10':recall})
        ann_trials.append({'ef':ef,'ann_recall_at_10':recall,**lat,**m})
        for i,(e,a) in enumerate(zip(oracle_probes,found,strict=True)):
            probe=f'dev:{queries[i]["query_id"]}' if i<len(queries) else f'product:{rows[probe_ids[i-len(queries)]]["product_id"]}'
            for method,rr in [('FAISS',e),('Qdrant',a)]:
                benchmark_rows.extend({'ef':ef,'probe_id':probe,'method':method,'rank':j,'product_id':p,'score':s} for j,(p,s) in enumerate(rr,1))
    eligible=[t for t in ann_trials if t['ann_recall_at_10']>=cfg['hnsw']['min_ann_recall']]
    chosen=min(eligible,key=lambda t:(t['latency_p95_ms'],-t['ann_recall_at_10'],t['ef'])) if eligible else max(ann_trials,key=lambda t:(t['ann_recall_at_10'],-t['latency_p95_ms']))
    if cfg['hnsw'].get('selected_ef') is not None:
        chosen=next(t for t in ann_trials if t['ef']==cfg['hnsw']['selected_ef'])
    ef=chosen['ef']; search=Search(db,embedder,name,ef)
    print('6. Consultas filtradas y mutaciones',flush=True)
    filtered=[]; filter_rows=[]
    for q in read('consultas_filtradas.csv').to_dict('records'):
        if (q['filter_field'],q['filter_operator'])!=('brand','equals'): raise ValueError('Filtro no soportado')
        v=embedder.encode([q['query_text']],'query')[0]; hits=search.search_vector(v,brand=q['filter_value']); global_hits=search.search_vector(v)
        if not hits or not all(h['brand']==q['filter_value'] for h in hits): raise RuntimeError('Filtro sin resultados o incorrecto')
        filtered.append({'workload_id':q['workload_id'],'query_text':q['query_text'],'brand':q['filter_value'],'n_hits':len(hits),'all_match':True,'excluded_global_ids':[h['product_id'] for h in global_hits if h['brand']!=q['filter_value']]})
        filter_rows.extend({'workload_id':q['workload_id'],**h} for h in hits)
    mutations=apply_mutations(db,name+'_mutations',rows,vectors,events(),embedder,field,ef)
    print('7. Calibración duplicados y congelación de parámetros',flush=True)
    dev_in=read('altas_desarrollo.csv').to_dict('records'); dev_cands=candidates(search,embedder,dev_in,field); tau,dup_metrics,trials=calibrate(dev_in,dev_cands)
    if cfg['duplicates'].get('threshold') is not None:
        from aurum_market.duplicates import metrics as duplicate_metrics
        tau=float(cfg['duplicates']['threshold']); dup_metrics=duplicate_metrics(dev_in,decisions(dev_cands,tau))
    final_config={**cfg,'embeddings':{**cfg['embeddings'],'revision':embedder.revision,'selected_field':field},'hnsw':{**cfg['hnsw'],'selected_ef':ef},'duplicates':{'threshold':tau,'role':'document','rule':'top1_cosine_gte_threshold'},'snapshot_sha256':checks['catalogo_productos.csv.gz'],'catalog_size':len(rows)}
    (output/'config_final.yaml').write_text(yaml.safe_dump(final_config,sort_keys=False,allow_unicode=True),encoding='utf-8')
    print('8. Exportación ciega sin reajustar parámetros',flush=True)
    blind=read('consultas_evaluacion.csv').to_dict('records'); search_rows=[]
    for q in blind:
        search_rows.extend({'evaluation_id':q['evaluation_id'],**{key:h[key] for key in ('rank','product_id','score')}} for h in search.search(q['query_text']))
    blind_in=read('altas_evaluacion.csv').to_dict('records'); dup_rows=decisions(candidates(search,embedder,blind_in,field),tau)
    result_search=validate_search(search_rows,[q['evaluation_id'] for q in blind],product_ids); result_dup=validate_duplicates(dup_rows,[r['incoming_id'] for r in blind_in],product_ids)
    end_to_end=latency(search.search,queries_text,warmup,reps)
    result_search.to_csv(output/'resultados_busqueda.csv',index=False); result_dup.to_csv(output/'resultados_duplicados.csv',index=False)
    analysis=error_cases(queries,exact_results,ann_rankings[ef],labels,filtered,mutations,dup_metrics)
    metrics={**{key:chosen[key] for key in ('ndcg_at_10','recall_at_10','mrr_at_10','ann_recall_at_10')},**end_to_end,'latency_scope':'end_to_end_embedding_count_and_qdrant','index_latency':{k:chosen[k] for k in ('latency_p50_ms','latency_p95_ms','n_measurements')},'duplicates':dup_metrics,'threshold':tau,'environment':environment(),'ingestion_seconds':ingestion_seconds,'catalog_count':len(rows),'index_status':index_status,'initial_index_status':initial_status,'relevant_labels':rel,'filters':filtered,'mutations_verified':mutations['state_verified'],'elapsed_seconds':time.perf_counter()-started}
    json_write(output/'metricas_desarrollo.json',metrics); json_write(output/'experiments.json',exp); json_write(output/'resultados_mutaciones.json',mutations); json_write(output/'analisis_errores.json',analysis)
    pd.DataFrame([{**e,'configuration':json.dumps(e['configuration'],ensure_ascii=False)} for e in exp]).to_csv(output/'experimentos.csv',index=False)
    for filename,records in [('rankings_desarrollo',rankings),('metricas_por_consulta',per_query),('rankings_ann',benchmark_rows),('resultados_filtros',filter_rows),('calibracion_duplicados',trials),('candidatos_desarrollo',dev_cands)]: pd.DataFrame(records).to_csv(output/f'{filename}.csv',index=False)
    from docs.report import make_report
    make_report(output,output/'informe_automatico.pdf')
    json_write(output/'execution_status.json',{'status':'complete','search_rows':len(result_search),'duplicate_rows':len(result_dup)})
    print('Finalizado. Resultados:',output,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); group=parser.add_mutually_exclusive_group(); group.add_argument('--sample',action='store_true',help='Prueba de muestra; no genera entrega'); group.add_argument('--baseline-only',action='store_true',help='Solo BM25 sin motor ni modelo'); group.add_argument('--cleanup',action='store_true',help='Borrar únicamente colecciones propias registradas')
    parser.add_argument('--config',type=Path,default=ROOT/'config.yaml',help='YAML inicial o configuración final congelada')
    run(parser.parse_args())
