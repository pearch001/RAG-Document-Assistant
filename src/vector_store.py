from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.schema import Document
from typing import List
import os


PERSIST_DIRECTORY = "./data/chroma_db"


def get_vector_store(embeddings: OpenAIEmbeddings, collection_name: str = "documents"):
    """
    Initialize ChromaDB vector store with persistent storage.

    Args:
        embeddings: OpenAIEmbeddings instance
        collection_name: Name of the collection (default: "documents")

    Returns:
        Chroma vector store instance
    """
    os.makedirs(PERSIST_DIRECTORY, exist_ok=True)

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    return vector_store


def store_documents(chunks: List[Document], embeddings: OpenAIEmbeddings, collection_name: str = "documents"):
    """
    Store document chunks with embeddings in ChromaDB.

    Args:
        chunks: List of Document objects to store
        embeddings: OpenAIEmbeddings instance
        collection_name: Name of the collection (default: "documents")

    Returns:
        Chroma vector store instance
    """
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY,
        collection_name=collection_name
    )
    return vector_store


def query_similar_documents(query: str, vector_store: Chroma, k: int = 5) -> List[Document]:
    """
    Query similar documents from the vector store.

    Args:
        query: Query string
        vector_store: Chroma vector store instance
        k: Number of results to return (default: 5)

    Returns:
        List of similar Document objects
    """
    results = vector_store.similarity_search(query, k=k)
    return results
