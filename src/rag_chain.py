from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
from typing import List, Dict
import os


def get_llm():
    """
    Initialize and return OpenAI GPT-4 model.

    Returns:
        ChatOpenAI instance
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")

    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0.7,
        openai_api_key=api_key
    )
    return llm


def build_rag_prompt(query: str, documents: List[Document]) -> str:
    """
    Build RAG prompt with context from retrieved documents.

    Args:
        query: User query
        documents: List of retrieved Document objects

    Returns:
        Formatted prompt string
    """
    context = "\n\n".join([doc.page_content for doc in documents])

    prompt_template = ChatPromptTemplate.from_template(
        """You are a helpful assistant. Use the following context to answer the question.
If you cannot answer the question based on the context, say so.

Context:
{context}

Question: {question}

Answer:"""
    )

    prompt = prompt_template.format(context=context, question=query)
    return prompt


def generate_answer(query: str, documents: List[Document]) -> Dict[str, any]:
    """
    Generate answer using RAG chain with retrieved documents.

    Args:
        query: User query
        documents: List of retrieved Document objects

    Returns:
        Dictionary with 'answer' and 'sources'
    """
    llm = get_llm()
    prompt = build_rag_prompt(query, documents)

    answer = llm.predict(prompt)

    sources = [
        {
            "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            "metadata": doc.metadata
        }
        for doc in documents
    ]

    return {
        "answer": answer,
        "sources": sources
    }
