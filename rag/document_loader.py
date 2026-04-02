"""
document_loader.py
Loads PDF, DOCX, and web page documents, then splits them into chunks.
"""

import io
import requests
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    WebBaseLoader,
)


# ---------------------------------------------------------------------------
# Chunking configuration
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def load_pdf(file_bytes: bytes, filename: str = "uploaded.pdf") -> List[Document]:
    """Load a PDF from raw bytes (e.g., a Streamlit UploadedFile)."""
    import tempfile, os

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = filename
    finally:
        os.unlink(tmp_path)

    return _splitter().split_documents(docs)


def load_docx(file_bytes: bytes, filename: str = "uploaded.docx") -> List[Document]:
    """Load a DOCX from raw bytes."""
    import tempfile, os

    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = Docx2txtLoader(tmp_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = filename
    finally:
        os.unlink(tmp_path)

    return _splitter().split_documents(docs)


def load_url(url: str) -> List[Document]:
    """Load a web page by URL."""
    loader = WebBaseLoader(web_paths=[url])
    docs = loader.load()
    return _splitter().split_documents(docs)


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def load_documents(
    pdf_files: List[tuple] = None,      # list of (filename, bytes)
    docx_files: List[tuple] = None,     # list of (filename, bytes)
    urls: List[str] = None,
) -> List[Document]:
    """
    Load and chunk documents from any combination of PDFs, DOCX files, and URLs.
    Returns a flat list of Document chunks.
    """
    all_chunks: List[Document] = []

    for filename, file_bytes in (pdf_files or []):
        all_chunks.extend(load_pdf(file_bytes, filename))

    for filename, file_bytes in (docx_files or []):
        all_chunks.extend(load_docx(file_bytes, filename))

    for url in (urls or []):
        all_chunks.extend(load_url(url))

    return all_chunks
