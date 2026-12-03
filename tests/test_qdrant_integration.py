"""Prueba opcional contra el servidor Docker real: RUN_QDRANT_TESTS=1."""
import os
import pytest
import numpy as np
from aurum_market.data import load_catalog
from aurum_market.database import Database

@pytest.mark.skipif(os.getenv('RUN_QDRANT_TESTS')!='1',reason='Requiere servidor Qdrant local; usa colecciones de actividad')
def test_native_sdk(tmp_path):
    pytest.importorskip('qdrant_client')
    # Usa el registro de propiedad del proyecto para no tocar una colección ajena.
    from aurum_market.data import ROOT
    import yaml
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text()); db=Database('http://127.0.0.1:6333',None,cfg,384,ROOT/'.cache')
    name='aurum_market_sample'; db.ensure(name)
    # No modificar una muestra ya poblada por main.py.
    if db.count(name): pytest.skip('La colección de muestra ya contiene datos')
    rows=load_catalog(True)[:2]; vec=np.zeros((2,384),dtype=np.float32); vec[0,0]=1; vec[1,1]=1
    try:
        db.upsert(name,rows,vec); db.upsert(name,rows,vec); assert db.count(name)==2
        h=db.query(name,vec[0],brand=rows[0]['brand'],exact=True); assert h and all(x['brand']==rows[0]['brand'] for x in h)
        db.delete_ids(name,[rows[0]['record_id']]); assert not db.fetch(name,[rows[0]['record_id']])
    finally: db.delete_ids(name,[r['record_id'] for r in rows])
