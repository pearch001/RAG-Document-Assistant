from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.schema import Document
from typing import List
import os


def load_document(file_path: str) -> List[Document]:
    """
    Load a document from a file path.
    Supports PDF and TXT files.

    Args:
        file_path: Path to the document file

    Returns:
        List of Document objects
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    file_extension = os.path.splitext(file_path)[1].lower()

    if file_extension == ".pdf":
        loader = PyPDFLoader(file_path)
    elif file_extension == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_extension}. Only .pdf and .txt are supported.")

    documents = loader.load()
    return documents
