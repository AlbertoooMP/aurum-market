"""Calibración sobre desarrollo; no se utilizan las etiquetas ciegas."""
import numpy as np
from .data import text_for,boolean

def candidates(search,embedder,rows,field):
    # Comparación ficha-ficha: ambas son documentos E5 (passage:).
    vectors=embedder.encode([text_for(r,field) for r in rows],'document')
    result=[]
    for row,vec in zip(rows,vectors,strict=True):
        hits=search.search_vector(vec,top_k=1)
        if not hits: raise RuntimeError('No hay candidato para la ficha')
        hit=hits[0]; result.append({'incoming_id':row['incoming_id'],'candidate_product_id':hit['product_id'],'score':hit['score']})
    return result

def decisions(candidates,threshold):
    return [{'incoming_id':c['incoming_id'],'predicted_duplicate':str(c['score']>=threshold).lower(),'matched_product_id':c['candidate_product_id'] if c['score']>=threshold else '', 'score':c['score']} for c in candidates]

def metrics(rows,pred):
    truth={r['incoming_id']:r for r in rows}; tp=fp=fn=tn=matches=0; errors=[]
    for p in pred:
        r=truth[p['incoming_id']]; y=boolean(r['is_duplicate']); yh=boolean(p['predicted_duplicate'])
        if y and yh:
            tp+=1; matches+=p['matched_product_id']==r['reference_product_id']
            if p['matched_product_id']!=r['reference_product_id']: errors.append({**p,'type':'wrong_candidate','reference_product_id':r['reference_product_id']})
        elif yh: fp+=1; errors.append({**p,'type':'false_positive'})
        elif y: fn+=1; errors.append({**p,'type':'false_negative','reference_product_id':r['reference_product_id']})
        else: tn+=1
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.
    return {'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,'tp':tp,'fp':fp,'fn':fn,'tn':tn,'correct_candidates':matches,'errors':errors}

def calibrate(rows,cands):
    scores=sorted(set(c['score'] for c in cands)); thresholds=[scores[0]]+[(a+b)/2 for a,b in zip(scores,scores[1:])]+[float(np.nextafter(scores[-1],np.inf))]
    trials=[]
    for tau in thresholds:
        m=metrics(rows,decisions(cands,tau)); trials.append({'threshold':tau,**{k:v for k,v in m.items() if k!='errors'}})
    # Mayor F1; desempate por identidad correcta, precisión y umbral conservador.
    best=max(trials,key=lambda t:(t['f1'],t['correct_candidates'],t['precision'],t['threshold']))
    tau=best['threshold']; return tau,metrics(rows,decisions(cands,tau)),trials
