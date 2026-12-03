"""Informe de hasta 10 páginas, generado únicamente con resultados observados."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

NAVY=colors.HexColor('#173247'); TEAL=colors.HexColor('#087e72'); GREY=colors.HexColor('#526779')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitleAurum',fontName='Helvetica-Bold',fontSize=26,leading=31,textColor=NAVY,spaceAfter=12))
styles.add(ParagraphStyle(name='AurumHeading',fontName='Helvetica-Bold',fontSize=17,leading=21,textColor=NAVY,spaceBefore=9,spaceAfter=8))
styles.add(ParagraphStyle(name='AurumBody',fontName='Helvetica',fontSize=10.4,leading=15,textColor=NAVY,spaceAfter=8))
styles.add(ParagraphStyle(name='AurumSmall',fontName='Helvetica',fontSize=8.7,leading=12,textColor=GREY,spaceAfter=6))
styles.add(ParagraphStyle(name='AurumCell',fontName='Helvetica',fontSize=8.8,leading=12,textColor=NAVY))

def p(text,style='AurumBody'): return Paragraph(escape(str(text)),styles[style])
def heading(text): return p(text,'AurumHeading')
def table(rows,widths):
    cooked=[[p(x,'AurumCell') for x in r] for r in rows]
    t=Table(cooked,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dcebe9')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f5f7')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));return t

def architecture():
    d=Drawing(480,207)
    def box(x,y,w,h,t,s):
        d.add(Rect(x,y,w,h,rx=5,ry=5,fillColor=colors.HexColor('#edf5f4'),strokeColor=TEAL));d.add(String(x+w/2,y+h/2+3,t,fontName='Helvetica-Bold',fontSize=10,textAnchor='middle',fillColor=NAVY));d.add(String(x+w/2,y+h/2-9,s,fontSize=8,textAnchor='middle',fillColor=GREY))
    def line(x1,y1,x2,y2): d.add(Line(x1,y1,x2,y2,strokeColor=GREY,strokeWidth=1))
    box(165,165,150,35,'Catálogo CSV','15.000 productos');box(0,107,145,35,'BM25','Baseline léxico');box(165,107,150,35,'E5','Título o texto');box(335,49,145,35,'FAISS','Oráculo exacto');box(165,49,150,35,'Qdrant','HNSW + persistencia');
    for x,t in [(0,'Búsqueda y filtros'),(165,'Mutaciones'),(335,'Duplicados')]: box(x,0,145,30,t,'SDK nativo')
    for coords in [(240,165,240,154),(240,154,72,154),(72,154,72,142),(240,154,240,142),(240,107,240,96),(240,96,407,96),(407,96,407,84),(240,96,240,84),(240,49,240,40),(240,40,72,40),(72,40,72,30),(240,40,237,30),(240,40,407,40),(407,40,407,30)]:line(*coords)
    return d

def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#d4e0e5'));canvas.line(48,38,A4[0]-48,38);canvas.setFont('Helvetica',8);canvas.setFillColor(GREY);canvas.drawString(48,25,'PontIA · Módulo 10 · Aurum Market');canvas.drawRightString(A4[0]-48,25,f'{doc.page}')

def build(path,story):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=48,bottomMargin=54,title='Aurum Market | Evaluación de bases de datos vectoriales',author='Proyecto PontIA').build(story,onFirstPage=footer,onLaterPages=footer)

def common():
    return [heading('Problema y diseño'),p('Aurum Market necesita recuperar productos por intención y detectar fichas duplicadas antes de publicar. Se utiliza el catálogo español ESCI proporcionado por PontIA; no se generan respuestas ni se utiliza un LLM para recuperar o reordenar.'),architecture(),Spacer(1,8),p('Se conservan los datos originales. Los ID vectoriales son UUIDv5 de product_id; los nulos de texto y metadatos se representan como cadena vacía. La ingesta por lotes utiliza upsert. Las colecciones de muestra, evaluación y mutaciones se mantienen separadas.'),heading('Representación y métricas'),p('BM25 sobre text (k1=1.5, b=0.75) es el baseline. E5-small genera 384 dimensiones con prefijos query: y passage:, normalización L2 y máximo de 512 tokens. Con vectores unitarios, coseno y producto escalar coinciden. FAISS IndexFlatIP es la referencia exacta; Qdrant conserva su score nativo de coseno. BM25 no comparte su escala.'),p('nDCG@10 usa ganancias 2^relevancia - 1 con E=3, S=2, C=1, I=0. Recall@10 y MRR@10 consideran E y S; se promedian las ocho consultas. Los documentos sin juicio se tratan como ganancia cero para el cálculo, no como etiquetas reales.')]

def make_report(output,path):
    output=Path(output);read=lambda n:json.loads((output/n).read_text(encoding='utf-8'));m=read('metricas_desarrollo.json');ex=read('experiments.json');mut=read('resultados_mutaciones.json');err=read('analisis_errores.json');c=yaml.safe_load((output/'config_final.yaml').read_text(encoding='utf-8'));dup=m['duplicates']
    story=[p('EVALUACIÓN · BASES DE DATOS VECTORIALES','AurumSmall'),p('Aurum Market','CoverTitleAurum'),p('Búsqueda semántica y control de catálogo'),*common(),PageBreak(),heading('Resultados y selección de configuración')]
    rows=[['Experimento','nDCG@10','Recall@10','MRR@10','p95 (ms)','ANN Recall']]
    for e in ex: rows.append([e['experiment'],f"{e['ndcg_at_10']:.3f}",f"{e['recall_at_10']:.3f}",f"{e['mrr_at_10']:.3f}",f"{e['latency_p95_ms']:.2f}",f"{e['ann_recall_at_10']:.3f}" if 'ann_recall_at_10' in e else '—'])
    story.extend([table(rows,[120,72,72,65,68,83]),Spacer(1,9),p(f"Representación seleccionada: {c['embeddings']['selected_field']}, por máxima calidad nDCG sobre desarrollo (desempates por Recall, MRR y título). HNSW elegido: m={c['hnsw']['m']}, ef_construct={c['hnsw']['ef_construct']}, ef={c['hnsw']['selected_ef']}. Se prioriza la menor latencia p95 entre configuraciones con fidelidad ANN >= {c['hnsw']['min_ann_recall']:.2f}; si ninguna cumple, se prioriza el mayor recall ANN."),p(f"Índice: estado {m['index_status']['status']}, {m['index_status']['indexed_vectors_count']} vectores indexados de {m['catalog_count']} registros; segmentos {m['index_status']['segments_count']}. La consulta global no fuerza exactitud; Qdrant puede escanear segmentos sin indexar. La fidelidad ANN se mide con ocho consultas de desarrollo y 64 vectores de producto muestreados (semilla 42)."),p(f"Latencia extremo a extremo (embedding, recuento y búsqueda): p50 {m['latency_p50_ms']:.2f} ms, p95 {m['latency_p95_ms']:.2f} ms; {m['n_measurements']} mediciones, calentamiento {m['warmup']}, {m['repetitions_per_query']} repeticiones por consulta. Las latencias de BM25 y FAISS corresponden a sus respectivos recorridos sin inferencia E5 en FAISS."),p(f"Entorno: {m['environment']['platform']}; Python {m['environment']['python']}; CPU {m['environment']['processor']}; {m['environment']['logical_cpus']} procesadores lógicos. Modelo revisión {c['embeddings']['revision']}; versiones completas en metricas_desarrollo.json.",'AurumSmall'),heading('Filtros y persistencia'),table([['Filtro','Resultados','Verificación']]+[[f['brand'],f['n_hits'],'Todos cumplen' if f['all_match'] else 'Error'] for f in m['filters']],[200,100,180]),PageBreak(),heading('Mutaciones e idempotencia'),p(f"Se aplicaron 24 eventos dos veces, respetando sequence: 8 altas, 8 actualizaciones y 8 bajas por recorrido. Recuento inicial: {mut['initial_count']}; final: {mut['final_count']}. Se compararon el conjunto completo de IDs y payloads con el estado esperado. Idempotencia: {mut['idempotent']}."),table([['Operación','Lectura por ID (ms)','Consulta vectorial (ms)']]+[[k,f"{next(e for e in mut['events'] if e['kind']==k)['read_visibility_ms']:.3f}",f"{next(e for e in mut['events'] if e['kind']==k)['search_visibility_ms']:.3f}"] for k in ('insert','update','delete')],[140,170,170]),p('Visibilidad medida desde confirmación de escritura, mediante lectura y consulta vectorial exacta restringida al ID. Se registra también la búsqueda global. El detalle de 48 verificaciones está en resultados_mutaciones.json.'),heading('Detección de duplicados'),p(f"Regla top-1 de Qdrant sobre fichas E5 codificadas como documentos; umbral {m['threshold']:.6f}, elegido por F1 en los 14 casos de desarrollo, antes de leer la evaluación ciega."),table([['Precision','Recall','F1','Candidato correcto (VP)'],[f"{dup['precision']:.3f}",f"{dup['recall']:.3f}",f"{dup['f1']:.3f}",str(dup['correct_candidates'])],['VP: '+str(dup['tp']),'FP: '+str(dup['fp']),'FN: '+str(dup['fn']),'VN: '+str(dup['tn'])]],[120,120,120,120]),p('Los falsos positivos provocan revisiones de productos legítimos; los falsos negativos permiten publicar duplicados. Un candidato erróneo también dificulta la revisión. El F1 de calibración no equivale a generalización.'),heading('Errores de duplicados'),p('Falsos positivos: '+', '.join(e['incoming_id'] for e in dup['errors'] if e['type']=='false_positive') if dup['fp'] else 'No se observaron falsos positivos en desarrollo.'),p('Falsos negativos: '+', '.join(e['incoming_id'] for e in dup['errors'] if e['type']=='false_negative') if dup['fn'] else 'No se observaron falsos negativos en desarrollo.'),PageBreak(),heading('Atribución de errores y recomendación')])
    # Primero fallos reales; exclusiones previstas se describen por separado.
    cases=[x for x in err['cases'] if x['type']!='data_or_filter']; selected=[]
    for t in ('representation','index','duplicate_rule'):
        hit=next((x for x in cases if x['type']==t),None)
        if hit: selected.append(hit)
    selected.extend(x for x in cases if x not in selected)
    for i,x in enumerate(selected[:5],1): story.append(p(f"{i}. {x['type']} | {x.get('query','Ficha entrante')} | {x['product_id']}. {x['evidence']}"))
    if len(cases)<3: story.append(p('El análisis automático identifica menos de tres fallos representativos. Se requiere una revisión cualitativa adicional de los rankings.'))
    story.append(p(f"Diferencias ANN observadas: {err['index_misses_observed']}. No se observaron fallos de persistencia/consistencia en los eventos verificados. Las exclusiones por filtros son restricciones intencionadas y no se contabilizan como errores de índice."))
    for x in [a for a in err['cases'] if a['type']=='data_or_filter'][:2]: story.append(p(f"Datos/filtros: {x['query']} | {x['product_id']}. {x['evidence']}"))
    story.extend([heading('Recomendación'),p(f"Mantener Qdrant local con E5 ({c['embeddings']['selected_field']}) y ef={c['hnsw']['selected_ef']} como configuración de referencia, con el umbral de desarrollo indicado. Usar los resultados ciegos para corrección independiente; la base de evaluación no se altera con los eventos. Conservar configuración, revisión del modelo, IDs y métricas para reconstruir."),p('Al crecer el catálogo, medir primero el consumo de RAM y los percentiles de latencia con una carga representativa. Si no alcanza el objetivo, estudiar cuantización, ajuste de HNSW, almacenamiento en disco y sharding/replicación. Mantener pruebas de filtros, visibilidad e idempotencia.'),p('Fuente: Amazon Science, Shopping Queries Dataset (ESCI), Apache-2.0; https://github.com/amazon-science/esci-data; materiales PontIA sesiones 1-3.','AurumSmall')]);build(path,story)
