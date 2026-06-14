"""
ChromaDB-backed Knowledge Base for PyTorch engineering patterns.

Provides RAG (Retrieval-Augmented Generation) context to the
Software Architect agent, ensuring generated code follows
established framework conventions and best practices.
"""

import json
from pathlib import Path
from typing import List
import chromadb
from config import KNOWLEDGE_DIR, CHROMA_DIR

class KnowledgeBase:
    """Local vector store wrapping ChromaDB in persistent disk mode."""

    COLLECTION_NAME = "engineering_reference"

    def __init__(self, persist_dir: Path | None = None):
        self._persist_dir = str(persist_dir or CHROMA_DIR)
        self._client = chromadb.PersistentClient(path=self._persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def initialize(self, force_reload: bool = False) -> int:
        """
        Seed the knowledge base from pytorch_patterns.json.
        Returns the number of patterns loaded.
        """
        patterns_file = KNOWLEDGE_DIR / "pytorch_patterns.json"
        if not patterns_file.exists():
            raise FileNotFoundError(f"Knowledge file not found: {patterns_file}")

        # Skip if already populated (unless force_reload is True)
        if self._collection.count() > 0 and not force_reload:
            return self._collection.count()

        # Reload: delete and recreate collection if force_reload is True
        if force_reload and self._collection.count() > 0:
            self._client.delete_collection(self.COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )

        with open(patterns_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            patterns = data.get("patterns", [])

        ids = []
        documents = []
        metadatas = []

        for p in patterns:
            ids.append(p["id"])
            documents.append(p["content"])
            metadatas.append({
                "category": p["category"],
                "framework": p["framework"],
                "tags": ",".join(p["tags"])
            })

        if ids:
            self._collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )

        return self._collection.count()

    def query(self, text: str, n_results: int = 5) -> List[dict]:
        """
        Query the knowledge base for relevant patterns.
        """
        if self._collection.count() == 0:
            return []

        results = self._collection.query(
            query_texts=[text],
            n_results=min(n_results, self._collection.count())
        )

        formatted_results = []
        if results and "documents" in results and results["documents"]:
            docs = results["documents"][0]
            ids = results["ids"][0]
            metas = results["metadatas"][0] if "metadatas" in results else [None] * len(docs)
            distances = results["distances"][0] if "distances" in results else [0.0] * len(docs)

            for doc, pid, meta, dist in zip(docs, ids, metas, distances):
                formatted_results.append({
                    "id": pid,
                    "content": doc,
                    "metadata": meta,
                    "distance": dist
                })

        return formatted_results