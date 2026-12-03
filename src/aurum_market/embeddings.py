"""E5 local; caché vinculada a contenido, revisión y parámetros."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .data import text_for

class Embedder:
    def __init__(self, config):
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download
        self.config = dict(config)
        # Resolver un commit real para poder reproducir el modelo y la caché.
        path = snapshot_download(repo_id=config['model'], revision=config.get('revision') or 'main', ignore_patterns=['onnx/*','openvino/*','*.h5','*.msgpack'] )
        self.revision = Path(path).name
        self.model = SentenceTransformer(path, device=config['device'])
        self.model.max_seq_length = config['max_length']
        if self.model.get_sentence_embedding_dimension() != config['dimension']:
            raise ValueError('Dimensión del modelo incorrecta')

    def encode(self, texts, role='query'):
        prefix = self.config['query_prefix' if role == 'query' else 'document_prefix']
        if not texts: return np.empty((0,self.config['dimension']), dtype=np.float32)
        result = self.model.encode([prefix+t for t in texts], batch_size=self.config['batch_size'], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=len(texts)>100)
        return validate_vectors(result, len(texts), self.config['dimension'])

    def documents(self, rows, field, cache_dir=None):
        texts = [text_for(r, field) for r in rows]
        key = cache_key(rows, texts, field, {**self.config, 'revision':self.revision})
        path = Path(cache_dir)/f'{key}.npy' if cache_dir else None
        if path and path.exists(): return validate_vectors(np.load(path, allow_pickle=False), len(rows), self.config['dimension'])
        result = self.encode(texts, 'document')
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp.npy'); np.save(tmp,result); tmp.replace(path)
        return result

def cache_key(rows, texts, field, config):
    h = hashlib.sha256(json.dumps({'field':field,'config':config},sort_keys=True).encode())
    for r,t in zip(rows,texts,strict=True):
        h.update(json.dumps([r['record_id'],t],ensure_ascii=False).encode()); h.update(b'\n')
    return h.hexdigest()

def validate_vectors(x,n,d):
    x=np.ascontiguousarray(x,dtype=np.float32)
    if x.shape != (n,d) or not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4):
        raise ValueError('Embeddings inválidos: forma, finitud o norma L2')
    return x
