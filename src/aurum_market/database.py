"""SDK nativo Qdrant: esquema, ingesta, filtros, persistencia y eventos."""
import json
import time
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from .data import batches, payload, record, event_kind, expected_state

class Database:
    def __init__(self, url, key, config, dimension, cache_dir):
        from qdrant_client import QdrantClient, models
        self.models=models; self.config=config; self.dimension=dimension
        # Actividad local: evita conexiones/limpieza en proveedores ajenos.
        parsed=urlparse(url)
        if parsed.scheme!='http' or parsed.hostname not in ('localhost','127.0.0.1') or parsed.port!=6333:
            raise ValueError('Esta actividad usa Qdrant local HTTP en el puerto 6333')
        self.client=QdrantClient(url=url,api_key=key or None,timeout=60)
        self.owners=Path(cache_dir)/'owned_collections.json'
        self.base=config['database']['collection']
        if self.base!='aurum_market': raise ValueError('Nombre de colección reservado al proyecto: aurum_market')
        self.allowed={self.base,self.base+'_sample',self.base+'_mutations'}
        try: self.client.get_collections()
        except Exception as e: raise RuntimeError('Qdrant no disponible. Ejecuta docker compose up -d --wait') from e

    def _owned(self):
        return set(json.loads(self.owners.read_text()) if self.owners.exists() else [])

    def _save(self, names):
        self.owners.parent.mkdir(parents=True,exist_ok=True)
        self.owners.write_text(json.dumps(sorted(names)),encoding='utf-8')

    def ensure(self,name):
        if name not in self.allowed: raise ValueError('Colección fuera de la actividad')
        m=self.models; cfg=self.config; owned=self._owned()
        if not self.client.collection_exists(name):
            self.client.create_collection(collection_name=name,
                vectors_config=m.VectorParams(size=self.dimension,distance=m.Distance.COSINE),
                hnsw_config=m.HnswConfigDiff(m=cfg['hnsw']['m'],ef_construct=cfg['hnsw']['ef_construct'],full_scan_threshold=cfg['database']['full_scan_threshold']),
                optimizers_config=m.OptimizersConfigDiff(indexing_threshold=cfg['database']['indexing_threshold']))
            self._save(owned|{name})
        elif name not in owned: raise RuntimeError(f'{name} ya existe pero no consta como propia; no se modificará')
        info=self.client.get_collection(name); v=info.config.params.vectors; h=info.config.hnsw_config
        if v.size!=self.dimension or v.distance!=m.Distance.COSINE or h.m!=cfg['hnsw']['m'] or h.ef_construct!=cfg['hnsw']['ef_construct'] or h.full_scan_threshold!=cfg['database']['full_scan_threshold'] or info.config.optimizer_config.indexing_threshold!=cfg['database']['indexing_threshold']:
            raise RuntimeError('Esquema incompatible. Limpia explícitamente las colecciones propias antes de cambiarlo')
        if 'metadata.brand' not in info.payload_schema:
            self.client.create_payload_index(name,field_name='metadata.brand',field_schema=m.PayloadSchemaType.KEYWORD,wait=True)

    def count(self,name): return self.client.count(name,exact=True).count

    def upsert(self,name,rows,vectors):
        if len(rows)!=len(vectors): raise ValueError('Filas y vectores desalineados')
        points=[self.models.PointStruct(id=r['record_id'],vector=v.tolist(),payload=payload(r)) for r,v in zip(rows,vectors,strict=True)]
        for batch in batches(points,self.config['database']['batch_size']):
            self.client.upsert(name,points=batch,wait=True)

    def delete_ids(self,name,ids):
        if name not in self._owned(): raise RuntimeError('Colección no propia')
        if ids: self.client.delete(name,points_selector=self.models.PointIdsList(points=ids),wait=True)

    def fetch(self,name,ids,with_vectors=False):
        return self.client.retrieve(name,ids=ids,with_payload=True,with_vectors=with_vectors)

    def snapshot(self,name,with_vectors=False):
        result={}; offset=None
        while True:
            points,offset=self.client.scroll(name,limit=256,offset=offset,with_payload=True,with_vectors=with_vectors)
            result.update({str(p.id):p for p in points})
            if offset is None: return result

    def verify_state(self,name,expected):
        actual=self.snapshot(name)
        if set(actual)!=set(expected) or self.count(name)!=len(expected): raise RuntimeError('Conjunto de IDs incorrecto')
        for rid,row in expected.items():
            if actual[rid].payload!=payload(row): raise RuntimeError(f'Payload incorrecto: {rid}')
        return len(actual)

    def wait_ready(self,name,expected,require_index=True):
        deadline=time.monotonic()+self.config['database']['timeout_seconds']
        while True:
            info=self.client.get_collection(name); count=self.count(name)
            status=getattr(info.status,'value',str(info.status)); indexed=info.indexed_vectors_count or 0
            # Qdrant puede mantener una cola/segmento pequeño sin indexar.
            if status=='green' and count==expected and (not require_index or indexed>0):
                return {'status':status,'count':count,'indexed_vectors_count':indexed,'segments_count':info.segments_count,'full_scan_threshold':info.config.hnsw_config.full_scan_threshold}
            if time.monotonic()>=deadline: raise TimeoutError(f'Colección no lista: {status}, {count}, indexados={indexed}')
            time.sleep(.5)

    def query(self,name,vector,k=10,brand=None,ef=128,exact=False,only_id=None):
        m=self.models
        if k<1: raise ValueError('top_k debe ser positivo')
        conditions=[m.FieldCondition(key='metadata.active',match=m.MatchValue(value=True))]
        if brand is not None: conditions.append(m.FieldCondition(key='metadata.brand',match=m.MatchValue(value=brand)))
        if only_id is not None: conditions.append(m.HasIdCondition(has_id=[only_id]))
        # Un filtro active de cardinalidad total se evita en benchmark ANN global:
        # la colección contiene solo productos activos (las bajas se borran).
        if brand is None and only_id is None: conditions=[]
        try:
            points=self.client.query_points(name,query=np.asarray(vector,dtype=np.float32).tolist(),query_filter=m.Filter(must=conditions) if conditions else None,search_params=m.SearchParams(hnsw_ef=ef,exact=exact),limit=k,with_payload=True).points
        except Exception as e: raise RuntimeError(f'Error de consulta Qdrant ({name}): {e}') from e
        results=[]
        for i,p in enumerate(points,1):
            meta=p.payload['metadata']; results.append({**meta,'rank':i,'score':float(p.score)})
        return results

    def cleanup(self):
        owned=self._owned(); deleted=[]
        for name in sorted(owned & self.allowed):
            if self.client.collection_exists(name): self.client.delete_collection(name); deleted.append(name)
        self._save(owned-set(self.allowed)); return deleted


def apply_mutations(db,name,rows,vectors,event_rows,embedder,field,ef):
    """Reinicia solo el estado de los IDs de eventos propios; conserva el catálogo de evaluación."""
    initial={r['record_id']:r for r in rows}; initial_ids=set(initial)
    expected=expected_state(rows,event_rows)
    by_id={r['record_id']:v for r,v in zip(rows,vectors,strict=True)}
    added=[e['record_id'] for e in event_rows if event_kind(e,initial_ids)=='insert']
    db.ensure(name)
    # Restauración explícita de la colección de prueba desde snapshot inicial.
    db.delete_ids(name,added); db.upsert(name,rows,vectors)
    db.wait_ready(name,len(rows)); db.verify_state(name,initial)
    changes=[record(e) for e in event_rows if e['operation']=='UPSERT']
    changed_vectors=embedder.documents(changes,field)
    new_vectors={r['record_id']:v for r,v in zip(changes,changed_vectors,strict=True)}
    evidence=[]
    for run in (1,2):
        for event in event_rows:
            r=record(event); rid=r['record_id']; kind=event_kind(event,initial_ids)
            vector=by_id[rid] if kind=='delete' else new_vectors[rid]
            started=time.perf_counter()
            if kind=='delete': db.delete_ids(name,[rid])
            else: db.upsert(name,[r],np.asarray([vector]))
            confirmed=time.perf_counter(); deadline=confirmed+db.config['database']['visibility_timeout_seconds']
            read_ms=search_ms=None; attempts=0
            while True:
                attempts+=1
                fetched=db.fetch(name,[rid],with_vectors=True)
                read_finished=time.perf_counter()
                hits=db.query(name,vector,k=1,ef=ef,exact=True,only_id=rid)
                search_finished=time.perf_counter()
                valid_read=not fetched if kind=='delete' else bool(fetched and fetched[0].payload==payload(r) and np.allclose(fetched[0].vector,vector,atol=2e-5))
                valid_search=not hits if kind=='delete' else bool(hits and hits[0]['record_id']==rid and hits[0]['catalog_version']==r['catalog_version'] and hits[0]['score']>0.999)
                if valid_read and read_ms is None: read_ms=(read_finished-confirmed)*1000
                if valid_search and search_ms is None: search_ms=(search_finished-confirmed)*1000
                if valid_read and valid_search: break
                if time.perf_counter()>=deadline: raise TimeoutError(f'Evento {event["event_id"]} no visible')
                time.sleep(.1)
            # Consulta global complementaria: la pertenencia al top-k no es garantía de existencia.
            global_hits=db.query(name,vector,k=10,ef=ef)
            if kind=='delete' and any(h['record_id']==rid for h in global_hits): raise RuntimeError('Baja aún recuperable')
            evidence.append({'run':run,'event_id':event['event_id'],'sequence':int(event['sequence']),'kind':kind,'record_id':rid,'write_ms':(confirmed-started)*1000,'read_visibility_ms':read_ms,'search_visibility_ms':search_ms,'attempts':attempts,'global_top10_contains_id':any(h['record_id']==rid for h in global_hits)})
        db.wait_ready(name,len(expected)); db.verify_state(name,expected)
    return {'initial_count':len(rows),'final_count':len(expected),'idempotent':True,'state_verified':True,'events':evidence}
