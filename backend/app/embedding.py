from langchain_ollama import OllamaEmbeddings

def embedding_function():
    embedder=OllamaEmbeddings(model="nomic-embed-text")
    return embedder

