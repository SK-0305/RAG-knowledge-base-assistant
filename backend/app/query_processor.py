from retrieval import hybrid_search
from generation import res_gen
def user_query(query_text:str):
    query_text_processed=" ".join(query_text.strip().split())
    data={
        "original_query":query_text,
        "processed_query":query_text_processed
    }
    result_dict=hybrid_search(data)
    res_gen(result_dict=result_dict)
    return {
        "original_query":query_text,
        "processed_query":query_text_processed
    }

