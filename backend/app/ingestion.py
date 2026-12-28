from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from embedding import embedding_function
from langchain_community.retrievers import BM25Retriever
import json,pickle
def load_document():
    document_loader=PyPDFDirectoryLoader("../data/uploads/")
    
    return document_loader.load()

def split_docs(documents:list[Document]):
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    return text_splitter.split_documents(documents)

def ingest_bm25(chunks:list[Document],index_path="../bm25_index.pkl"):

    bm25_retriever=BM25Retriever.from_documents(documents=chunks)

    with open(index_path,"wb") as f:
        pickle.dump(bm25_retriever,f)
    print("file printed")

def create_json_chunks(documents:list[Document]):
    
    extracted_text=""
    page_number=""
    i=0
    while i!=len(documents):
        current_source=documents[i].metadata['source'].split("\\")[-1]
        total_pages=documents[i].metadata['total_pages']
        content=[]
        filename=current_source
        
        for j in range(i,total_pages+i):
            page_number=documents[j].metadata['page_label']      
            extracted_text=documents[j].page_content
            content.append(
                    {
                        "page_number":page_number,
                        "extracted_text":extracted_text,
                        "metadata":documents[j].metadata
                    }
            )
            
        i+=total_pages
        with open(file=f"../data/processed/{filename}.json",mode="w",encoding="utf_8") as f:
            json.dump(content,f,indent=4)
           

def calculate_chunk_ids(chunks):

    last_page_id=None
    current_chunk_index=0

    for chunk in chunks:
        source=chunk.metadata.get("source")
        page=chunk.metadata.get("page")
        current_page_id=f"{source}:{page}"

        if current_page_id==last_page_id:
            current_chunk_index+=1
        else:
            current_chunk_index=0

        chunk_id=f"{current_page_id}:{current_chunk_index}"
        last_page_id=current_page_id

        chunk.metadata["id"]=chunk_id
    return chunks

def add_to_chroma(chunks:list[Document]):
    db=Chroma(embedding_function=embedding_function(),persist_directory="../vector_db")

    chunks_with_ids=calculate_chunk_ids(chunks=chunks)

    existing_items=db.get(include=[])
    
    existing_ids=set(existing_items["ids"])

    new_chunks=[]

    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        new_chunk_ids=[chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks,id=new_chunk_ids)
    else:
        print("No new data to be added")

def process_pdf():
    documents=load_document()
    create_json_chunks(documents=documents)

    chunks=split_docs(documents=documents)

    add_to_chroma(chunks=chunks)
    ingest_bm25(chunks=chunks)
process_pdf()




    
    




