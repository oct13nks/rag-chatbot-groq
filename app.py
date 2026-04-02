"""
app.py  —  RAG Chatbot powered by Ollama + ChromaDB
Run with:  streamlit run app.py
"""

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from rag.document_loader import load_documents
from rag.vectorstore import add_documents
from rag.chain import build_rag_chain
from rag.memory_agent import MemoryAgent


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 RAG Chatbot")
st.caption("Ask questions about your uploaded documents. Powered by Groq + ChromaDB.")


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "memory_agent" not in st.session_state:
    st.session_state.memory_agent = None

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False


# ---------------------------------------------------------------------------
# Sidebar — settings & document ingestion
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        help="Get a free key at https://console.groq.com",
    )

    llm_model = st.selectbox(
        "Groq LLM model",
        options=[
            "llama3-8b-8192",
            "llama3-70b-8192",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        index=0,
        help="All models are free on Groq.",
    )

    embed_model = st.selectbox(
        "Embedding model",
        options=[
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "paraphrase-multilingual-MiniLM-L12-v2",
        ],
        index=0,
        help="Local HuggingFace model — downloaded once, runs offline.",
    )

    retrieval_k = st.slider(
        "Chunks to retrieve (k)",
        min_value=1,
        max_value=10,
        value=4,
        help="Number of document chunks passed to the LLM as context.",
    )

    max_turns = st.slider(
        "Max verbatim turns (memory)",
        min_value=2,
        max_value=30,
        value=10,
        help="Older turns beyond this limit are auto-summarised by the LLM to save context.",
    )

    st.divider()
    st.header("📂 Load Documents")

    # PDF upload
    pdf_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )

    # DOCX upload
    docx_files = st.file_uploader(
        "Upload Word documents (.docx)",
        type=["docx"],
        accept_multiple_files=True,
        key="docx_uploader",
    )

    # URLs
    url_input = st.text_area(
        "Web page URLs (one per line)",
        placeholder="https://example.com/article",
        height=100,
    )

    col1, col2 = st.columns(2)

    with col1:
        ingest_btn = st.button("➕ Ingest", use_container_width=True)

    with col2:
        clear_btn = st.button("🗑️ Clear DB", use_container_width=True)

    # --- Ingest documents ---
    if ingest_btn:
        pdfs  = [(f.name, f.read()) for f in (pdf_files  or [])]
        docxs = [(f.name, f.read()) for f in (docx_files or [])]
        urls  = [u.strip() for u in url_input.splitlines() if u.strip()]

        if not pdfs and not docxs and not urls:
            st.warning("Please upload at least one document or enter a URL.")
        else:
            with st.spinner("Loading & indexing documents…"):
                try:
                    chunks = load_documents(
                        pdf_files=pdfs,
                        docx_files=docxs,
                        urls=urls,
                    )
                    n = add_documents(chunks, embed_model=embed_model)
                    st.session_state.docs_loaded = True
                    # Rebuild chain and memory agent with current settings
                    st.session_state.rag_chain = build_rag_chain(
                        llm_model=llm_model,
                        embed_model=embed_model,
                        k=retrieval_k,
                        api_key=groq_api_key,
                    )
                    if st.session_state.memory_agent is None:
                        st.session_state.memory_agent = MemoryAgent(
                            llm_model=llm_model,
                            embed_model=embed_model,
                            max_turns=max_turns,
                            api_key=groq_api_key,
                        )
                    st.success(f"✅ Indexed {n} chunks into ChromaDB.")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    # --- Clear the vector store ---
    if clear_btn:
        with st.spinner("Clearing vector store…"):
            try:
                agent = st.session_state.memory_agent
                if agent:
                    agent.clear_vectorstore()
                    agent.clear_history()
                else:
                    from rag.vectorstore import clear_vectorstore
                    clear_vectorstore(embed_model=embed_model)
                st.session_state.docs_loaded = False
                st.session_state.rag_chain = None
                st.session_state.memory_agent = None
                st.success("Vector store cleared.")
            except Exception as e:
                st.error(f"Clear failed: {e}")

    st.divider()

    # Build / rebuild chain button (useful after changing model settings)
    if st.button("🔄 (Re)build Chain", use_container_width=True):
        with st.spinner("Building RAG chain…"):
            try:
                st.session_state.rag_chain = build_rag_chain(
                    llm_model=llm_model,
                    embed_model=embed_model,
                    k=retrieval_k,
                    api_key=groq_api_key,
                )
                # Re-create memory agent to pick up any config changes
                st.session_state.memory_agent = MemoryAgent(
                    llm_model=llm_model,
                    embed_model=embed_model,
                    max_turns=max_turns,
                    api_key=groq_api_key,
                )
                st.success("Chain and memory agent ready.")
            except Exception as e:
                st.error(f"Chain build failed: {e}")

    if st.button("🧹 Clear Chat History", use_container_width=True):
        if st.session_state.memory_agent:
            st.session_state.memory_agent.clear_history()
        st.rerun()

    st.divider()
    st.header("🧠 Memory Stats")
    if st.session_state.memory_agent:
        stats = st.session_state.memory_agent.get_memory_stats()
        st.metric("Recent turns", f"{stats['recent_turns']} / {stats['max_turns']}")
        st.metric("Vector store chunks", stats["vector_store_chunks"])
        if stats["indexed_sources"]:
            st.caption("**Indexed sources:**")
            for src in stats["indexed_sources"]:
                st.caption(f"• {src}")
        if stats["has_summary"]:
            with st.expander("📝 History summary"):
                st.caption(stats["summary_preview"])
        if stats.get("error"):
            st.warning(f"DB read error: {stats['error']}")
    else:
        st.caption("Memory agent not initialised yet — ingest documents or rebuild the chain.")

    st.divider()
    st.caption(
        "**Quick start**\n"
        "1. `ollama pull llama3.2`\n"
        "2. `ollama pull nomic-embed-text`\n"
        "3. Upload docs → Ingest\n"
        "4. Start chatting!"
    )


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

# Render existing messages (verbatim turns only — summary is kept as context, not displayed)
_agent = st.session_state.memory_agent
for msg in (_agent.get_display_history() if _agent else []):
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# Chat input
user_input = st.chat_input("Ask a question about your documents…")

if user_input:
    # Ensure the chain and memory agent exist
    if st.session_state.rag_chain is None:
        try:
            st.session_state.rag_chain = build_rag_chain(
                llm_model=llm_model,
                embed_model=embed_model,
                k=retrieval_k,
                api_key=groq_api_key,
            )
        except Exception as e:
            st.error(f"Could not build RAG chain: {e}")
            st.stop()

    if st.session_state.memory_agent is None:
        st.session_state.memory_agent = MemoryAgent(
            llm_model=llm_model,
            embed_model=embed_model,
            max_turns=max_turns,
            api_key=groq_api_key,
        )

    memory_agent = st.session_state.memory_agent

    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream / invoke the chain
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = st.session_state.rag_chain.invoke(
                    {
                        "input": user_input,
                        "chat_history": memory_agent.get_history(),
                    }
                )
                answer = result["answer"]
                context_docs = result.get("context", [])
            except Exception as e:
                answer = f"⚠️ Error: {e}"
                context_docs = []

        st.markdown(answer)

        # Show source documents in an expander
        if context_docs:
            with st.expander("📄 Source chunks used"):
                for i, doc in enumerate(context_docs, 1):
                    source = doc.metadata.get("source", "unknown")
                    page   = doc.metadata.get("page", "")
                    label  = f"**[{i}] {source}" + (f" — page {page + 1}" if page != "" else "") + "**"
                    st.markdown(label)
                    st.caption(doc.page_content[:500] + ("…" if len(doc.page_content) > 500 else ""))
                    st.divider()

    # Update memory agent (handles auto-compression internally)
    memory_agent.add_turn(user_input, answer)
