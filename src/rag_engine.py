"""Core RAG engine for retrieval-augmented generation."""

from typing import List, Dict, Any, Optional, Generator
from openai import OpenAI

import config
from src.vector_store import VectorStore
from src.bm25_index import BM25Index
from src.hybrid_search import HybridSearch
from src.chat_history import ChatHistory
from src.document_processor import DocumentProcessor, DocumentChunk


class RAGEngine:
    """Main RAG engine combining retrieval and generation."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        bm25_index: Optional[BM25Index] = None,
        in_memory: bool = False
    ):
        self.vector_store = vector_store or VectorStore(in_memory=in_memory)
        self.bm25_index = bm25_index or BM25Index()
        self.hybrid_search = HybridSearch(self.vector_store, self.bm25_index)
        self.document_processor = DocumentProcessor()
        self.openai_client = OpenAI(api_key=config.OPENAI_API_KEY)

    def ingest_document(
        self,
        file_content: bytes,
        filename: str,
        show_progress: bool = True
    ) -> int:
        """
        Ingest a document into the RAG system.

        Returns the number of chunks created.
        """
        # Process document into chunks
        chunks = self.document_processor.process_uploaded_file(
            file_content=file_content,
            filename=filename,
            save_to_disk=True
        )

        # Add to vector store
        num_added = self.vector_store.add_chunks(chunks, show_progress=show_progress)

        # Add to BM25 index
        bm25_docs = [
            {
                "text": chunk.text,
                "chunk_id": chunk.chunk_id,
                "metadata": chunk.metadata
            }
            for chunk in chunks
        ]
        self.bm25_index.add_documents(bm25_docs)

        return num_added

    def delete_document(self, filename: str):
        """Remove a document from the RAG system."""
        self.vector_store.delete_by_filename(filename)
        self.bm25_index.delete_by_filename(filename)

    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K,
        use_hybrid: bool = True
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant documents for a query."""
        return self.hybrid_search.search(
            query=query,
            top_k=top_k,
            use_hybrid=use_hybrid
        )

    def _build_context(self, results: List[Dict[str, Any]]) -> str:
        """Build context string from retrieval results."""
        if not results:
            return "No relevant context found."

        context_parts = []
        for i, result in enumerate(results, 1):
            source = result.get("metadata", {}).get("filename", "Unknown")
            text = result.get("text", "")
            context_parts.append(f"[Source {i}: {source}]\n{text}")

        return "\n\n".join(context_parts)

    def _build_sources(self, results: List[Dict[str, Any]]) -> List[Dict]:
        """Build source citations from retrieval results."""
        sources = []
        for result in results:
            metadata = result.get("metadata", {})
            sources.append({
                "filename": metadata.get("filename", "Unknown"),
                "chunk_index": metadata.get("chunk_index", 0),
                "text_preview": result.get("text", "")[:200] + "...",
                "score": result.get("rrf_score") or result.get("score", 0)
            })
        return sources

    def generate_response(
        self,
        query: str,
        chat_history: ChatHistory,
        top_k: int = config.TOP_K,
        use_hybrid: bool = True,
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        Generate a response using RAG.

        Returns:
            Dict with 'response' and 'sources' keys
        """
        # Retrieve relevant documents
        results = self.retrieve(query, top_k=top_k, use_hybrid=use_hybrid)

        # Build context and prompt
        context = self._build_context(results)
        history_str = chat_history.get_history_for_prompt()

        system_prompt = config.SYSTEM_PROMPT.format(
            context=context,
            chat_history=history_str
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]

        # Generate response
        if stream:
            return {
                "stream": self._stream_response(messages),
                "sources": self._build_sources(results)
            }
        else:
            response = self.openai_client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=messages,
                temperature=0.7,
                max_tokens=1024
            )

            return {
                "response": response.choices[0].message.content,
                "sources": self._build_sources(results)
            }

    def _stream_response(
        self,
        messages: List[Dict[str, str]]
    ) -> Generator[str, None, None]:
        """Stream response tokens."""
        stream = self.openai_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def query(
        self,
        query: str,
        chat_history: ChatHistory,
        top_k: int = config.TOP_K,
        use_hybrid: bool = True
    ) -> Dict[str, Any]:
        """
        Main query interface - retrieves context and generates response.

        Also updates chat history automatically.
        """
        # Add user message to history
        chat_history.add_user_message(query)

        # Generate response
        result = self.generate_response(
            query=query,
            chat_history=chat_history,
            top_k=top_k,
            use_hybrid=use_hybrid
        )

        # Add assistant response to history
        chat_history.add_assistant_message(
            content=result["response"],
            sources=result["sources"]
        )

        return result

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG system."""
        collection_info = self.vector_store.get_collection_info()
        return {
            "vector_store": collection_info,
            "bm25_documents": self.bm25_index.get_document_count(),
            "indexed_files": self.vector_store.list_documents()
        }
