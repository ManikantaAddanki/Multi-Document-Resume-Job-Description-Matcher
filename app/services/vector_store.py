"""FAISS vector store with native IDSelectorArray metadata filtering and disk persistence."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import faiss
import numpy as np

from app.config import settings
from app.models import DocumentSummary, ResumeChunk, RetrievedChunk


class FaissMetadataStore:
    """Stores resume chunks in a FAISS IndexFlatIP with metadata filtering by section and doc_id."""

    def __init__(self, index_dir: Optional[Path] = None) -> None:
        self.index_dir = index_dir or settings.INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.dimension: Optional[int] = None
        self.embedding_backend: str = ""
        self.chunks: List[ResumeChunk] = []
        self.documents: Dict[str, DocumentSummary] = {}
        self._load_if_exists()

    def _index_path(self) -> Path:
        return self.index_dir / "resumes.faiss"

    def _meta_path(self) -> Path:
        return self.index_dir / "metadata.json"

    def _load_if_exists(self) -> None:
        idx_path = self._index_path()
        meta_path = self._meta_path()
        if not (idx_path.exists() and meta_path.exists()):
            return
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            self.dimension = payload.get("dimension")
            self.embedding_backend = payload.get("embedding_backend", "")
            self.chunks = [ResumeChunk(**c) for c in payload.get("chunks", [])]
            self.documents = {
                doc_id: DocumentSummary(**doc)
                for doc_id, doc in payload.get("documents", {}).items()
            }
            self.index = faiss.read_index(str(idx_path))
        except Exception:
            self.clear()

    def _persist(self) -> None:
        if self.index is None or self.dimension is None:
            return
        faiss.write_index(self.index, str(self._index_path()))
        payload = {
            "dimension": self.dimension,
            "embedding_backend": self.embedding_backend,
            "chunks": [c.dict() for c in self.chunks],
            "documents": {doc_id: d.dict() for doc_id, d in self.documents.items()},
        }
        self._meta_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_document(
        self,
        summary: DocumentSummary,
        chunks: List[ResumeChunk],
        embeddings: np.ndarray,
        embedding_backend: str,
    ) -> None:
        """Add a parsed resume document and its L2-normalized chunk embeddings to FAISS."""
        if not chunks:
            return
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embeddings row count must match number of chunks.")

        dim = int(embeddings.shape[1])

        # Reset index if embedding backend or dimension changed so vectors remain comparable
        if self.index is None or self.dimension != dim or (
            self.embedding_backend and self.embedding_backend != embedding_backend
        ):
            self.index = faiss.IndexFlatIP(dim)
            self.dimension = dim
            self.embedding_backend = embedding_backend
            self.chunks = []
            self.documents = {}

        # Replace existing doc with same doc_id if re-uploaded
        if summary.doc_id in self.documents:
            self.delete_document(summary.doc_id, persist=False)

        self.index.add(np.ascontiguousarray(embeddings, dtype="float32"))
        self.chunks.extend(chunks)
        self.documents[summary.doc_id] = summary
        self._persist()

    def delete_document(
        self,
        doc_id: str,
        user_id: Optional[str] = None,
        persist: bool = True,
    ) -> bool:
        """Remove a document by doc_id (optionally scoped to user_id) and rebuild FAISS."""
        doc = self.documents.get(doc_id)
        if not doc or (user_id is not None and doc.user_id != user_id):
            return False

        keep_indices = [i for i, c in enumerate(self.chunks) if c.metadata.doc_id != doc_id]
        surviving_chunks = [self.chunks[i] for i in keep_indices]
        del self.documents[doc_id]

        if not surviving_chunks or self.index is None:
            self.clear()
            return True

        # Reconstruct surviving vectors directly from IndexFlatIP
        all_vecs = np.vstack([self.index.reconstruct(i) for i in keep_indices]).astype("float32")
        new_index = faiss.IndexFlatIP(self.dimension)
        new_index.add(all_vecs)
        self.index = new_index
        self.chunks = surviving_chunks
        if persist:
            self._persist()
        return True

    def clear_user_documents(self, user_id: str) -> int:
        """Remove all documents belonging to a specific user."""
        doc_ids = [doc_id for doc_id, d in self.documents.items() if d.user_id == user_id]
        for doc_id in doc_ids:
            self.delete_document(doc_id, user_id=user_id, persist=False)
        if doc_ids and self.index is not None:
            self._persist()
        return len(doc_ids)

    def list_documents(self, user_id: Optional[str] = None) -> List[DocumentSummary]:
        """Return indexed documents, optionally filtered by user_id."""
        if user_id is None:
            return list(self.documents.values())
        return [d for d in self.documents.values() if d.user_id == user_id]

    def clear(self) -> None:
        """Remove all documents and delete persisted index files."""
        self.index = None
        self.dimension = None
        self.embedding_backend = ""
        self.chunks = []
        self.documents = {}
        for p in (self._index_path(), self._meta_path()):
            if p.exists():
                p.unlink()

    def get_chunks(
        self,
        sections: Optional[Sequence[str]] = None,
        doc_ids: Optional[Sequence[str]] = None,
        user_id: Optional[str] = None,
    ) -> List[ResumeChunk]:
        """Return raw stored chunks matching optional metadata filters."""
        section_set = {s.lower() for s in sections} if sections else None
        doc_set = set(doc_ids) if doc_ids else None
        return [
            chunk
            for chunk in self.chunks
            if (user_id is None or chunk.metadata.user_id == user_id)
            and (section_set is None or chunk.metadata.section.lower() in section_set)
            and (doc_set is None or chunk.metadata.doc_id in doc_set)
        ]

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        sections: Optional[Sequence[str]] = None,
        doc_ids: Optional[Sequence[str]] = None,
        user_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Perform cosine similarity search in FAISS filtered by user_id, section, and doc_id."""
        if self.index is None or not self.chunks:
            return []

        section_set = {s.lower() for s in sections if s.lower() != "all"} if sections else None
        doc_set = set(doc_ids) if doc_ids else None

        matching_ids = [
            idx
            for idx, chunk in enumerate(self.chunks)
            if (user_id is None or chunk.metadata.user_id == user_id)
            and (section_set is None or chunk.metadata.section.lower() in section_set)
            and (doc_set is None or chunk.metadata.doc_id in doc_set)
        ]
        if not matching_ids:
            return []

        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        k = min(top_k, len(matching_ids))

        selector = faiss.IDSelectorArray(np.array(matching_ids, dtype="int64"))
        params = faiss.SearchParameters(sel=selector)
        scores, indices = self.index.search(q, k, params=params)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            # Clamp cosine similarity to [0, 1] for intuitive match percentages
            clipped_sim = max(0.0, min(1.0, float(score)))
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.metadata.chunk_id,
                    doc_id=chunk.metadata.doc_id,
                    filename=chunk.metadata.filename,
                    section=chunk.metadata.section,
                    page=chunk.metadata.page,
                    similarity=round(clipped_sim, 4),
                    text=chunk.text,
                )
            )
        return results
