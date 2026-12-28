from langchain_chroma import Chroma
from embedding import embedding_function
from citations import get_citations

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
import pickle

BM25_INDEX_PATH="../bm25_index.pkl"
# def bm25_search(processed_query, k=5):
#     with open(BM25_INDEX_PATH, "rb") as f:
#         bm25_retriever = pickle.load(f)

#     bm25_retriever.k=k

#     results = bm25_retriever.invoke(processed_query)
#     return results

# def vector_search(proc_query:str):
#     db=Chroma(embedding_function=embedding_function(),persist_directory="../vector_db")

#     results=db.similarity_search(query=proc_query,k=5)

#     return results
def get_bm25_retriever(k=5):
    
    with open(BM25_INDEX_PATH, "rb") as f:
        bm25_retriever = pickle.load(f)
    
    bm25_retriever.k=k

    return bm25_retriever
def get_vector_retriever():
    db=Chroma(embedding_function=embedding_function(),persist_directory="../vector_db")
    vector_retriever = db.as_retriever(
        search_kwargs={"k": 5}
    )
    return vector_retriever

def RRF():
    bm25_retriever=get_bm25_retriever()
    vector_retriever=get_vector_retriever()
    
    rrf_retriever=EnsembleRetriever(
        retrievers=[bm25_retriever,vector_retriever],
        weights=[0.5,0.5]
    )

    return rrf_retriever
    
def hybrid_search(query_dict:dict):
    processed_query=query_dict["processed_query"]

    rrf=RRF()
    result=rrf.invoke(processed_query)
    print(result)
    # source=get_citations(results=result)
    # print(source)
    return {
        **query_dict,
        "result":result
    }


    
