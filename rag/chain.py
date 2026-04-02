"""
chain.py
Builds a conversational RAG chain:
  user question + chat history → retriever → LLM → answer
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# Rephrases the follow-up question to be standalone (using chat history)
CONTEXTUALIZE_SYSTEM = (
    "Given the chat history and the latest user question, "
    "reformulate the question as a standalone question that can be understood "
    "without the chat history. Do NOT answer it — just restate it if needed, "
    "or return it as-is if it is already standalone."
)

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", CONTEXTUALIZE_SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# Main QA prompt
QA_SYSTEM = (
    "You are a helpful assistant. Use the following retrieved context to answer "
    "the user's question. If the context does not contain enough information, "
    "say so honestly — do not make things up.\n\n"
    "Context:\n{context}"
)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


# ---------------------------------------------------------------------------
# Chain factory
# ---------------------------------------------------------------------------

def build_rag_chain(llm_model: str, embed_model: str, k: int = 4, api_key: str = ""):
    """
    Build and return a conversational RAG chain using Groq LLM.

    Parameters
    ----------
    llm_model   : Groq model name (e.g. "llama3-8b-8192")
    embed_model : HuggingFace sentence-transformers model name
    k           : Number of chunks to retrieve per query
    api_key     : Groq API key

    Returns
    -------
    A LangChain runnable chain that accepts {"input": str, "chat_history": list}
    and returns {"answer": str, "context": list[Document]}
    """
    import os
    from rag.vectorstore import get_retriever  # local import to avoid circular

    if api_key:
        os.environ["GROQ_API_KEY"] = api_key

    llm = ChatGroq(model=llm_model, temperature=0.2)
    retriever = get_retriever(embed_model=embed_model, k=k)

    # Step 1: rewrite question to be standalone
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, CONTEXTUALIZE_PROMPT
    )

    # Step 2: answer using retrieved context
    qa_chain = create_stuff_documents_chain(llm, QA_PROMPT)

    # Combine both steps
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)
    return rag_chain
