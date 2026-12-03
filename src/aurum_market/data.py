"""Carga sin modificar los datos originales y contrato de IDs."""
import hashlib
import json
from pathlib import Path
from uuid import UUID, uuid5
import pandas as pd

NAMESPACE = UUID('34ef9344-7a3f-5eb2-b30b-aceff745758d')
FIELDS = ['record_id', 'product_id', 'title', 'brand', 'color', 'locale', 'text', 'catalog_version', 'active']
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datos'

def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(name, directory=DATA):
    return pd.read_csv(Path(directory) / name, keep_default_na=False, dtype={'product_id': str, 'record_id': str, 'reference_product_id': str})

def verify_manifest(directory=DATA):
    manifest = json.loads((Path(directory) / 'manifest.json').read_text(encoding='utf-8'))
    checked = {}
    for name, digest in manifest['files'].items():
        if '/alumnado/' in name:
            path = Path(directory) / Path(name).name
            actual = sha256(path)
            if actual != digest:
                raise ValueError(f'Checksum incorrecto: {path.name}')
            checked[path.name] = actual
    return checked

def clean(value):
    return '' if pd.isna(value) else str(value).strip()

def boolean(value):
    v = str(value).strip().lower()
    if v in ('true', '1'): return True
    if v in ('false', '0'): return False
    raise ValueError(f'Booleano inválido: {value}')

def record(row):
    r = {k: clean(row[k]) for k in FIELDS[:-2]}
    r['catalog_version'] = int(row['catalog_version'])
    r['active'] = boolean(row['active'])
    if not r['product_id'] or str(uuid5(NAMESPACE, r['product_id'])) != r['record_id']:
        raise ValueError(f'ID incompatible: {r["record_id"]}')
    if (r['active'] and not r['title']) or r['catalog_version'] < 1:
        raise ValueError('Título o versión inválidos')
    return r

def load_catalog(sample=False, directory=DATA):
    df = read('catalogo_muestra.csv' if sample else 'catalogo_productos.csv.gz', directory)
    rows = [record(r) for r in df.to_dict('records')]
    if len(rows) != (1500 if sample else 15000): raise ValueError('Tamaño de catálogo inesperado')
    for key in ('record_id','product_id'):
        if len({r[key] for r in rows}) != len(rows): raise ValueError(f'IDs duplicados: {key}')
    if not all(r['active'] for r in rows): raise ValueError('Catálogo inicial con inactivos')
    return rows

def text_for(row, field):
    if field not in ('title','text'): raise ValueError(field)
    return clean(row.get(field, '')) or clean(row.get('title', ''))

def payload(row):
    return {'text': row['text'], 'metadata': {k: row[k] for k in FIELDS if k != 'text'}}

def batches(items, size):
    if size < 1: raise ValueError('batch_size debe ser positivo')
    for i in range(0, len(items), size): yield items[i:i+size]

def events(directory=DATA):
    rows = read('eventos_catalogo.csv', directory).sort_values('sequence').to_dict('records')
    if [r['sequence'] for r in rows] != list(range(1,25)): raise ValueError('Secuencia inválida')
    return rows

def event_kind(event, initial_ids):
    if event['operation'] == 'DELETE':
        if boolean(event['active']): raise ValueError('DELETE activo')
        return 'delete'
    if event['operation'] != 'UPSERT' or not boolean(event['active']): raise ValueError('Evento inválido')
    return 'update' if event['record_id'] in initial_ids else 'insert'

def expected_state(rows, event_rows):
    state = {r['record_id']: r for r in rows}
    for event in event_rows:
        r = record(event)
        if event['operation'] == 'DELETE': state.pop(r['record_id'], None)
        elif event['operation'] == 'UPSERT': state[r['record_id']] = r
        else: raise ValueError('Operación desconocida')
    return state
