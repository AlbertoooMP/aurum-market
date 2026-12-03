"""BM25 disperso (sesión 1) y FAISS exacto (sesión 2)."""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from .data import text_for

class BM25:
    def __init__(self,rows,k1=1.5,b=0.75):
        self.rows=rows
        self.vectorizer=CountVectorizer(dtype=np.float64)
        counts=self.vectorizer.fit_transform([text_for(r,'text') for r in rows]).tocoo()
        lengths=np.asarray(counts.sum(axis=1)).ravel()
        df=np.bincount(counts.col,minlength=counts.shape[1])
        idf=np.log1p((len(rows)-df+0.5)/(df+0.5))
        counts.data=counts.data*(k1+1)/(counts.data+k1*(1-b+b*lengths[counts.row]/max(lengths.mean(),1e-12)))*idf[counts.col]
        self.matrix=counts.tocsr()

    def search(self,query,k=10):
        q=self.vectorizer.transform([query]); q.data[:]=1
        scores=(self.matrix@q.T).toarray().ravel()
        order=np.argsort(-scores,kind='stable')[:k]
        return [(self.rows[i]['product_id'],float(scores[i])) for i in order]

class ExactIndex:
    def __init__(self,rows,vectors):
        import faiss
        faiss.omp_set_num_threads(1)
        self.rows=rows
        self.index=faiss.IndexFlatIP(vectors.shape[1]); self.index.add(np.ascontiguousarray(vectors,dtype=np.float32))

    def search(self,vector,k=10):
        scores,ids=self.index.search(np.asarray(vector,dtype=np.float32).reshape(1,-1),k)
        return [(self.rows[i]['product_id'],float(s)) for i,s in zip(ids[0],scores[0]) if i>=0]
