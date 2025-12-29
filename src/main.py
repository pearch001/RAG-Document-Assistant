from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import uuid
import shutil
from dotenv import load_dotenv

from src.document_loader import load_document
from src.text_chunker import chunk_documents
from src.embeddings import get_embeddings_model
from src.vector_store import store_documents, get_vector_store, query_similar_documents
from src.rag_chain import generate_answer

load_dotenv()

app = FastAPI(title="RAG Document Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "./data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a document (PDF or TXT).
    """
    # Validate file type
    if not file.filename.endswith(('.pdf', '.txt')):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported")

    # Generate unique document ID
    doc_id = str(uuid.uuid4())
    file_extension = os.path.splitext(file.filename)[1]
    file_path = os.path.join(UPLOAD_DIR, f"{doc_id}{file_extension}")

    # Save uploaded file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Load document
        documents = load_document(file_path)

        # Chunk documents
        chunks = chunk_documents(documents)

        # Create embeddings and store in vector DB
        embeddings = get_embeddings_model()
        store_documents(chunks, embeddings)

        return {
            "message": "Document uploaded and processed successfully",
            "document_id": doc_id,
            "filename": file.filename,
            "chunks_created": len(chunks)
        }

    except Exception as e:
        # Clean up file if processing fails
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


class QueryRequest(BaseModel):
    question: str


@app.post("/query")
async def query_documents(request: QueryRequest):
    """
    Query the RAG system with a question.
    """
    try:
        # Get embeddings and vector store
        embeddings = get_embeddings_model()
        vector_store = get_vector_store(embeddings)

        # Retrieve relevant chunks
        relevant_docs = query_similar_documents(request.question, vector_store, k=5)

        if not relevant_docs:
            return {
                "answer": "No relevant documents found. Please upload documents first.",
                "sources": []
            }

        # Generate answer using RAG chain
        result = generate_answer(request.question, relevant_docs)

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")
