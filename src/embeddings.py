from langchain.embeddings import OpenAIEmbeddings
from langchain.schema import Document
from typing import List
import os


def get_embeddings_model():
    """
    Initialize and return OpenAI embeddings model.

    Returns:
        OpenAIEmbeddings instance using text-embedding-ada-002
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        openai_api_key=api_key
    )
    return embeddings


def create_embeddings(chunks: List[Document]):
    """
    Create embeddings from text chunks.

    Args:
        chunks: List of Document objects to embed

    Returns:
        OpenAIEmbeddings model (can be used with vector stores)
    """
    embeddings_model = get_embeddings_model()
    return embeddings_model
