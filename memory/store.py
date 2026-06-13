import uuid
from datetime import datetime, timezone

import chromadb

from memory.embedder import embed


class ResearchMemory:
    def __init__(self, persist_dir: str = "chroma_db") -> None:
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name="research_sessions",
            metadata={"hnsw:space": "cosine"},
        )

    def save_research(self, question: str, summary: str, source_url: str) -> None:
        self._collection.add(
            ids=[str(uuid.uuid4())],
            embeddings=[embed(summary)],
            documents=[summary],
            metadatas=[{
                "question": question,
                "source_url": source_url,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }],
        )

    def retrieve_relevant(self, query: str, n_results: int = 3) -> list[dict]:
        count = self._collection.count()
        if count == 0:
            return []

        results = self._collection.query(
            query_embeddings=[embed(query)],
            n_results=min(n_results, count),
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            if dist < 0.8:
                output.append({
                    "text": doc,
                    "question": meta.get("question", ""),
                    "source_url": meta.get("source_url", ""),
                    "distance": dist,
                })
        return output

    def get_stats(self) -> dict:
        return {
            "total_documents": self._collection.count(),
            "collection_name": self._collection.name,
        }
