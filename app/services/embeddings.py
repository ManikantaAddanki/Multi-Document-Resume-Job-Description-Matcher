"""Embedding providers: Gemini API embeddings with deterministic local hybrid fallback."""

import hashlib
import math
import re
from typing import List, Optional

import numpy as np

from app.config import settings

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover
    genai = None

_TOKEN_RE = re.compile(r"[a-z0-9\+\#\.]{2,}")

# Domain-aware synonym normalization so local fallback aligns related resume/JD terms
_SYNONYMS = {
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "llm": "large language model",
    "llms": "large language model",
    "rag": "retrieval augmented generation",
    "ci/cd": "continuous integration deployment",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "tf": "tensorflow",
    "gcp": "google cloud",
    "aws": "amazon web services",
    "rest": "restful api",
    "apis": "api",
    "microservices": "microservice architecture",
    "vector": "embedding vector database",
    "chromadb": "vector database chroma",
    "faiss": "vector database faiss",
}


class EmbeddingService:
    """Produces L2-normalized dense embeddings via Gemini or local hashed n-gram projection."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = (api_key or settings.GEMINI_API_KEY or "").strip()
        self._embed_model = settings.GEMINI_EMBED_MODEL
        self._gemini_failed = False

    def configure_api_key(self, api_key: Optional[str]) -> None:
        cleaned = (api_key or "").strip()
        if cleaned and cleaned != self._api_key:
            self._api_key = cleaned
            self._gemini_failed = False

    @property
    def active_backend(self) -> str:
        if self._api_key and genai is not None and not self._gemini_failed:
            return f"gemini ({self._embed_model})"
        return f"local-semantic-{settings.LOCAL_EMBED_DIM}d"

    def embed_texts(self, texts: List[str], task_type: str = "retrieval_document") -> np.ndarray:
        """Embed a batch of texts into an L2-normalized float32 numpy array (N, D)."""
        if not texts:
            return np.zeros((0, settings.LOCAL_EMBED_DIM), dtype="float32")

        if self._api_key and genai is not None and not self._gemini_failed:
            try:
                return self._embed_with_gemini(texts, task_type=task_type)
            except Exception:
                self._gemini_failed = True

        return self._embed_locally(texts)

    def _embed_with_gemini(self, texts: List[str], task_type: str) -> np.ndarray:
        genai.configure(api_key=self._api_key)
        candidate_models = [self._embed_model, "models/gemini-embedding-001", "models/embedding-001"]
        last_err: Optional[Exception] = None

        for model_name in dict.fromkeys(candidate_models):
            try:
                vectors: List[List[float]] = []
                for text in texts:
                    resp = genai.embed_content(
                        model=model_name,
                        content=text,
                        task_type=task_type,
                    )
                    vectors.append(resp["embedding"])
                self._embed_model = model_name
                arr = np.asarray(vectors, dtype="float32")
                return self._l2_normalize(arr)
            except Exception as exc:
                last_err = exc
                continue

        raise RuntimeError(f"Gemini embedding failed: {last_err}")

    def _embed_locally(self, texts: List[str]) -> np.ndarray:
        """Deterministic 384-d signed feature hashing over normalized tokens, bigrams, and char 3-grams."""
        dim = settings.LOCAL_EMBED_DIM
        mat = np.zeros((len(texts), dim), dtype="float32")

        for row_idx, raw_text in enumerate(texts):
            lowered = raw_text.lower()
            tokens = _TOKEN_RE.findall(lowered)
            expanded: List[str] = []
            for tok in tokens:
                expanded.append(tok)
                if tok in _SYNONYMS:
                    expanded.extend(_SYNONYMS[tok].split())

            # Unigrams (weight 1.0)
            for tok in expanded:
                self._hash_add(mat[row_idx], f"w:{tok}", 1.0, dim)
                # Character 3-grams for morphological similarity (e.g., react/reactjs, embed/embedding)
                if len(tok) >= 4:
                    padded = f"<{tok}>"
                    for i in range(len(padded) - 2):
                        self._hash_add(mat[row_idx], f"c:{padded[i:i+3]}", 0.35, dim)

            # Word bigrams (weight 0.8)
            for i in range(len(expanded) - 1):
                self._hash_add(mat[row_idx], f"b:{expanded[i]}_{expanded[i+1]}", 0.8, dim)

        return self._l2_normalize(mat)

    @staticmethod
    def _hash_add(vec: np.ndarray, feature: str, weight: float, dim: int) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    @staticmethod
    def _l2_normalize(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0:
            return arr
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (arr / norms).astype("float32")
