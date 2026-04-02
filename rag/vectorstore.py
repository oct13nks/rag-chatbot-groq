"""
vectorstore.py
Manages a persistent ChromaDB collection backed by HuggingFace sentence-transformers.
"""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


CHROMA_DIR = str(Path(__file__).parent.parent / "chroma_db")
COLLECTION_NAME = "rag_knowledge_base"


def _embeddings(embed_model: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=embed_model)


def get_vectorstore(embed_model: str) -> Chroma:
    """Return (or create) the persistent Chroma vector store."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_embeddings(embed_model),
        persist_directory=CHROMA_DIR,
    )


def add_documents(docs: List[Document], embed_model: str) -> int:
    """
    Add document chunks to the vector store.
    Returns the number of chunks added.
    """
    if not docs:
        return 0
    vs = get_vectorstore(embed_model)
    vs.add_documents(docs)
    return len(docs)


def get_retriever(embed_model: str, k: int = 4):
    """Return a retriever that fetches the top-k relevant chunks."""
    vs = get_vectorstore(embed_model)
    return vs.as_retriever(search_type="similarity", search_kwargs={"k": k})


def clear_vectorstore(embed_model: str) -> None:
    """Delete all documents from the collection."""
    vs = get_vectorstore(embed_model)
    vs.delete_collection()
