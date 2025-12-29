# RAG Document Assistant

A powerful Retrieval-Augmented Generation (RAG) system that allows you to upload documents and query them using natural language. Built with LangChain, ChromaDB, OpenAI GPT-4, and FastAPI.

## Features

- 📄 **Document Upload**: Support for PDF and TXT files
- 🔍 **Semantic Search**: ChromaDB vector database for efficient document retrieval
- 🤖 **AI-Powered Answers**: GPT-4 generates accurate answers based on your documents
- 📚 **Source Attribution**: Returns relevant document chunks as sources for transparency
- 🚀 **FastAPI Backend**: RESTful API with automatic documentation
- 💾 **Persistent Storage**: Documents and embeddings stored locally

## Architecture

```
┌─────────────┐
│  Upload Doc │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ Document Loader │  (PDF/TXT)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Text Chunker   │  (1000 chars, 200 overlap)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Embeddings    │  (text-embedding-ada-002)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   ChromaDB      │  (Vector Store)
└─────────────────┘

Query Flow:
User Question → Embeddings → ChromaDB Similarity Search → GPT-4 → Answer + Sources
```

## Prerequisites

- Python 3.8+
- OpenAI API key

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd RagAssistant
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-api-key-here
   ```

## Running the Application

Start the FastAPI server:

```bash
uvicorn src.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

## API Documentation

Once running, visit:
- **Interactive API Docs (Swagger)**: http://localhost:8000/docs
- **Alternative Docs (ReDoc)**: http://localhost:8000/redoc

### Endpoints

#### 1. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy"
}
```

#### 2. Upload Document
```http
POST /upload
Content-Type: multipart/form-data
```

**Parameters:**
- `file`: PDF or TXT file (form-data)

**Response:**
```json
{
  "message": "Document uploaded and processed successfully",
  "document_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "example.pdf",
  "chunks_created": 15
}
```

**Example (curl):**
```bash
curl -X POST "http://localhost:8000/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.pdf"
```

**Example (Python):**
```python
import requests

with open("document.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/upload",
        files={"file": f}
    )
print(response.json())
```

#### 3. Query Documents
```http
POST /query
Content-Type: application/json
```

**Request Body:**
```json
{
  "question": "What is the main topic of the document?"
}
```

**Response:**
```json
{
  "answer": "The main topic of the document is...",
  "sources": [
    {
      "content": "Relevant text snippet from document...",
      "metadata": {
        "source": "path/to/document.pdf",
        "page": 1
      }
    }
  ]
}
```

**Example (curl):**
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?"}'
```

**Example (Python):**
```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={"question": "What is the main topic of the document?"}
)
print(response.json())
```

## Project Structure

```
RagAssistant/
├── src/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── document_loader.py   # PDF/TXT document loading
│   ├── text_chunker.py      # Text chunking logic
│   ├── embeddings.py        # OpenAI embeddings
│   ├── vector_store.py      # ChromaDB vector store
│   └── rag_chain.py         # RAG chain with GPT-4
├── data/
│   ├── uploads/             # Uploaded documents
│   └── chroma_db/           # ChromaDB persistent storage
├── .env.example             # Environment variables template
├── .env                     # Your environment variables (not in git)
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Configuration

### Chunk Settings
Modify in `src/text_chunker.py`:
```python
chunk_size=1000      # Maximum chunk size in characters
chunk_overlap=200    # Overlap between chunks
```

### Retrieval Settings
Modify in `src/vector_store.py`:
```python
k=5  # Number of similar documents to retrieve
```

### Model Settings
Modify in `src/rag_chain.py`:
```python
model="gpt-4"        # OpenAI model
temperature=0.7      # Response creativity (0-1)
```

## Technology Stack

- **FastAPI**: Modern web framework for building APIs
- **LangChain**: Framework for LLM applications
- **ChromaDB**: Vector database for embeddings
- **OpenAI**: GPT-4 for generation, text-embedding-ada-002 for embeddings
- **Python-dotenv**: Environment variable management
- **Uvicorn**: ASGI server

## How It Works

1. **Document Upload**:
   - User uploads a PDF or TXT file
   - Document is loaded and parsed
   - Text is split into chunks (1000 chars with 200 overlap)
   - Each chunk is embedded using OpenAI's embedding model
   - Embeddings are stored in ChromaDB

2. **Query Processing**:
   - User submits a question
   - Question is embedded using the same model
   - ChromaDB finds the 5 most similar document chunks
   - Retrieved chunks are sent to GPT-4 as context
   - GPT-4 generates an answer based on the context
   - Answer and source chunks are returned to user

## Troubleshooting

### Import Errors
If you encounter import errors when running the server, ensure you're running from the project root:
```bash
cd /path/to/RagAssistant
uvicorn src.main:app --reload
```

### Missing API Key
```
Error: OPENAI_API_KEY not found in environment variables
```
Make sure you've created `.env` file with your API key.

### ChromaDB Errors
Delete the ChromaDB directory and re-upload documents:
```bash
rm -rf data/chroma_db
```

## Future Enhancements

- [ ] Support for more file formats (DOCX, HTML, Markdown)
- [ ] User authentication and multi-tenancy
- [ ] Document management (list, delete documents)
- [ ] Streaming responses for real-time answers
- [ ] Conversation history and follow-up questions
- [ ] Support for multiple vector stores
- [ ] Web UI for easier interaction
- [ ] Docker containerization

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Built with [LangChain](https://github.com/langchain-ai/langchain)
- Powered by [OpenAI](https://openai.com/)
- Vector storage by [ChromaDB](https://www.trychroma.com/)
- API framework by [FastAPI](https://fastapi.tiangolo.com/)
