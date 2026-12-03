"""Interfaz sencilla para consultas de negocio."""
class Search:
    def __init__(self,db,embedder,collection,ef):
        self.db=db; self.embedder=embedder; self.collection=collection; self.ef=ef
    def search(self,query,top_k=10,brand=None):
        if not isinstance(query,str) or not query.strip(): raise ValueError('Consulta vacía')
        if top_k<1: raise ValueError('top_k debe ser positivo')
        if self.db.count(self.collection)==0: return []
        vector=self.embedder.encode([query.strip()],'query')[0]
        return self.search_vector(vector,top_k,brand)
    def search_vector(self,vector,top_k=10,brand=None):
        return self.db.query(self.collection,vector,k=top_k,brand=brand,ef=self.ef)
