# RAG Chatbot — Groq + ChromaDB + Streamlit

A Retrieval-Augmented Generation (RAG) chatbot that answers questions based on your own documents (PDFs, Word files, or web pages). Uses the free **Groq API** for fast LLM inference and local **HuggingFace** models for embeddings — no GPU required.

---

## Stack

| Layer | Technology |
|---|---|
| LLM | [Groq API](https://console.groq.com) — `llama3`, `mixtral`, `gemma2` |
| Embeddings | [HuggingFace sentence-transformers](https://www.sbert.net) (local, offline) |
| Vector Store | [ChromaDB](https://www.trychroma.com) (persistent, on-disk) |
| Document Loaders | LangChain — PDF, DOCX, Web pages |
| UI | [Streamlit](https://streamlit.io) |
| Framework | [LangChain](https://python.langchain.com) |

---

## Prerequisites

### 1. Get a free Groq API key
Sign up at https://console.groq.com and copy your API key.  
All listed models are available on the free tier.

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

> The HuggingFace embedding model is downloaded automatically on first run and cached locally. No API key needed for embeddings.

---

## Running the app

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## How to use

1. **Enter your Groq API key** in the sidebar.
2. **Select a Groq LLM model** (default: `llama3-8b-8192`).
3. **Select an embedding model** (default: `all-MiniLM-L6-v2`).
4. **Upload documents** — PDF files, Word (.docx) files, and/or web page URLs.
5. Click **➕ Ingest** to chunk and embed your documents into ChromaDB.
6. **Start chatting** — the bot retrieves relevant chunks and answers using your documents.
7. Source chunks are shown in an expandable section under every answer.

---

## Project structure

```
gen_ai_project/
├── app.py                    # Streamlit UI
├── requirements.txt
├── README.md
├── chroma_db/                # Created automatically — persistent vector store
└── rag/
    ├── __init__.py
    ├── document_loader.py    # PDF / DOCX / URL loading & chunking
    ├── vectorstore.py        # ChromaDB helpers (add / retrieve / clear)
    ├── chain.py              # Conversational RAG chain (LangChain + Groq)
    └── memory_agent.py       # Short-term & long-term memory management
```

---

## Configuration options

| Setting | Default | Options / Description |
|---|---|---|
| Groq LLM model | `llama3-8b-8192` | `llama3-70b-8192`, `llama-3.1-8b-instant`, `mixtral-8x7b-32768`, `gemma2-9b-it` |
| Embedding model | `all-MiniLM-L6-v2` | `all-mpnet-base-v2`, `paraphrase-multilingual-MiniLM-L12-v2` |
| Retrieval k | `4` | Number of document chunks retrieved per query (1–10) |
| Max verbatim turns | `10` | Older turns beyond this limit are auto-summarised to save context |

---

## Memory management

The `MemoryAgent` handles two types of memory automatically:

- **Short-term:** Keeps recent conversation turns verbatim. When the number of turns exceeds `Max verbatim turns`, the oldest turns are compressed into a summary by the LLM — preventing context-window overflow without losing conversation context.
- **Long-term:** ChromaDB vector store persists your indexed documents across sessions until you clear it.

---

## Notes

- ChromaDB data is stored in `chroma_db/` relative to the project root.  
  Delete this folder (or use the **Clear DB** button) to reset the knowledge base.
- The chat history is cleared when you refresh the page or click **Clear Chat History**.
- Chunk size is set to 1000 characters with 150-character overlap for balanced retrieval.
