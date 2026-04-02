"""
memory_agent.py
A self-contained agent that manages both types of memory in the RAG chatbot:

  Short-term — the in-session chat history. When the number of conversation
               turns exceeds `max_turns`, the oldest turns are automatically
               summarised into a SystemMessage using the Ollama LLM, preventing
               context-window overflow.

  Long-term  — the ChromaDB vector store. Exposes helpers to inspect the
               collection (chunk count, indexed sources) and clear it fully
               or by source.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


class MemoryAgent:
    """
    Manages short-term conversation memory and long-term vector-store memory.

    Parameters
    ----------
    llm_model   : Ollama model used for summarisation (same as chat model).
    embed_model : Ollama model used for embeddings (same as ingestion model).
    max_turns   : Maximum number of human/AI turn *pairs* kept verbatim.
                  When exceeded the oldest turns are compressed into a summary.
    """

    def __init__(self, llm_model: str, embed_model: str, max_turns: int = 10, api_key: str = ""):
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.max_turns = max_turns
        self.api_key = api_key

        # Verbatim recent turns (HumanMessage / AIMessage)
        self._history: List = []
        # Running summary of compressed older turns
        self._summary: Optional[str] = None

    # ------------------------------------------------------------------
    # Short-term memory helpers
    # ------------------------------------------------------------------

    def add_turn(self, human_text: str, ai_text: str) -> None:
        """
        Append one human/AI pair and auto-compress if needed.
        Call this after every successful RAG chain response.
        """
        self._history.append(HumanMessage(content=human_text))
        self._history.append(AIMessage(content=ai_text))

        if self._turn_count() > self.max_turns:
            self._compress()

    def get_history(self) -> List:
        """
        Return the history list ready to pass straight to the RAG chain
        as the `chat_history` key.

        If older turns were compressed, the summary is prepended as a
        single SystemMessage so the LLM retains the broader context.
        """
        if self._summary:
            return [
                SystemMessage(
                    content=f"Summary of earlier conversation:\n{self._summary}"
                )
            ] + self._history
        return list(self._history)

    def get_display_history(self) -> List:
        """
        Return only the verbatim HumanMessage / AIMessage turns — suitable
        for rendering chat bubbles in the UI (SystemMessage is excluded).
        """
        return list(self._history)

    def clear_history(self) -> None:
        """Wipe conversation history and any accumulated summary."""
        self._history = []
        self._summary = None

    @property
    def turn_count(self) -> int:
        """Number of human/AI turn pairs currently in verbatim memory."""
        return self._turn_count()

    @property
    def has_summary(self) -> bool:
        """True if older turns have been compressed into a summary."""
        return self._summary is not None

    @property
    def summary_text(self) -> Optional[str]:
        """The accumulated summary, or None."""
        return self._summary

    # ------------------------------------------------------------------
    # Long-term memory helpers (ChromaDB)
    # ------------------------------------------------------------------

    def get_vectorstore_stats(self) -> Dict[str, Any]:
        """
        Inspect the ChromaDB collection and return diagnostic info.

        Returns
        -------
        dict with keys:
          vector_store_chunks  — total number of stored chunks (int)
          indexed_sources      — deduplicated list of source file/URL names
          error                — error message string if the DB could not be read
        """
        from rag.vectorstore import get_vectorstore  # avoid circular at module load

        try:
            vs = get_vectorstore(self.embed_model)
            collection = vs._collection
            doc_count = collection.count()
            result = collection.get(include=["metadatas"])
            sources = sorted(
                {
                    m.get("source", "unknown")
                    for m in (result.get("metadatas") or [])
                }
            )
        except Exception as exc:
            return {"vector_store_chunks": -1, "indexed_sources": [], "error": str(exc)}

        return {
            "vector_store_chunks": doc_count,
            "indexed_sources": sources,
            "error": None,
        }

    def clear_vectorstore(self) -> None:
        """Delete all documents from the ChromaDB collection."""
        from rag.vectorstore import clear_vectorstore
        clear_vectorstore(embed_model=self.embed_model)

    def clear_source(self, source_name: str) -> int:
        """
        Remove all chunks whose `source` metadata equals `source_name`.

        Returns the number of chunks deleted.
        """
        from rag.vectorstore import get_vectorstore

        vs = get_vectorstore(self.embed_model)
        collection = vs._collection
        result = collection.get(
            where={"source": source_name}, include=["metadatas"]
        )
        ids = result.get("ids", [])
        if ids:
            collection.delete(ids=ids)
        return len(ids)

    # ------------------------------------------------------------------
    # Full snapshot
    # ------------------------------------------------------------------

    def get_memory_stats(self) -> Dict[str, Any]:
        """
        Return a combined snapshot of both short-term and long-term memory.
        Useful for sidebar diagnostics in the UI.
        """
        vs_stats = self.get_vectorstore_stats()
        summary_preview = None
        if self._summary:
            summary_preview = (
                self._summary[:250] + "…"
                if len(self._summary) > 250
                else self._summary
            )

        return {
            # short-term
            "recent_turns": self._turn_count(),
            "max_turns": self.max_turns,
            "has_summary": self.has_summary,
            "summary_preview": summary_preview,
            # long-term
            **vs_stats,
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _turn_count(self) -> int:
        return len(self._history) // 2

    def _compress(self) -> None:
        """
        Summarise the oldest turns that exceed `max_turns` using the LLM,
        then replace them with the accumulated summary.
        """
        import os
        from langchain_groq import ChatGroq
        from langchain_core.prompts import ChatPromptTemplate

        if self.api_key:
            os.environ["GROQ_API_KEY"] = self.api_key

        keep_messages = self.max_turns * 2           # verbatim messages to keep
        to_compress   = self._history[:-keep_messages]
        to_keep       = self._history[-keep_messages:]

        # Build a plain-text transcript of the turns being compressed
        transcript = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in to_compress
        )

        llm = ChatGroq(model=self.llm_model, temperature=0)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a conversation summariser. "
                    "Produce a concise 3-5 sentence summary of the dialogue below, "
                    "preserving all important facts, entities, and decisions.",
                ),
                ("human", "{transcript}"),
            ]
        )
        chain   = prompt | llm
        new_summary = chain.invoke({"transcript": transcript}).content

        # Merge with any pre-existing summary
        if self._summary:
            merge_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Merge the two conversation summaries below into one "
                        "concise paragraph, preserving all key information.",
                    ),
                    (
                        "human",
                        "Earlier summary:\n{old}\n\nNewer summary:\n{new}",
                    ),
                ]
            )
            merge_chain = merge_prompt | llm
            self._summary = merge_chain.invoke(
                {"old": self._summary, "new": new_summary}
            ).content
        else:
            self._summary = new_summary

        self._history = to_keep
