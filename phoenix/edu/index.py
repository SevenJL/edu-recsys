"""
FAISS ANN index for candidate retrieval.

- <= 10K candidates: IndexFlatIP (exact dot-product, ~0.1ms)
- > 10K: IndexHNSWFlat (graph-based approximate, ~1ms)
- Supports: build, search, add, remove
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in envs without faiss
    faiss = None

log = logging.getLogger(__name__)


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


class AnnIndex:
    """FAISS wrapper for approximate nearest neighbor search (inner product)."""

    def __init__(self, dim: int = 64, max_candidates: int = 10000):
        self.dim = dim
        self.max_candidates = max_candidates
        self.index = None
        self.id_map: Dict[int, str] = {}  # internal_idx -> video_id
        self.embeddings: Optional[np.ndarray] = None
        self._built = False

    def build(self, embeddings: np.ndarray, ids: List[str]):
        """Build index from embeddings and IDs."""
        N = len(ids)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape[0] != N:
            raise ValueError(f"Shape mismatch: {embeddings.shape[0]} vs {len(ids)}")
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dim:
            raise ValueError(f"Embedding shape must be [N, {self.dim}], got {embeddings.shape}")

        embeddings = _normalize_rows(embeddings)
        self.id_map = {i: vid for i, vid in enumerate(ids)}

        if faiss is None:
            self.index = None
            self.embeddings = embeddings
            log.info("[ANN] FAISS unavailable; using NumPy exact search for %d vectors", N)
        else:
            if N <= self.max_candidates:
                self.index = faiss.IndexFlatIP(self.dim)
            else:
                # HNSW: 32 connections per node, good recall/speed tradeoff
                self.index = faiss.IndexHNSWFlat(self.dim, 32)
                log.info("[FAISS] Using HNSW index for %d candidates", N)
            self.index.add(embeddings)
            self.embeddings = None
        self._built = True
        log.info("[ANN] Index built: %d vectors, dim=%d", N, self.dim)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[str, float]]:
        """Search top-k nearest neighbors. query: [D] or [1, D]."""
        if not self._built:
            raise RuntimeError("Index not built. Call build() first.")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 2 or query.shape[1] != self.dim:
            raise ValueError(f"Query shape must be [B, {self.dim}], got {query.shape}")
        query = _normalize_rows(query)

        if self.index is None:
            if self.embeddings is None:
                raise RuntimeError("NumPy index is missing embeddings.")
            scores = query @ self.embeddings.T
            order = np.argsort(-scores, axis=1)[:, :k]
            top_scores = np.take_along_axis(scores, order, axis=1)
            indices = order
            scores = top_scores
        else:
            scores, indices = self.index.search(query, k)

        results = []
        for i, s in zip(indices[0], scores[0]):
            if i >= 0 and i < len(self.id_map):
                results.append((self.id_map[i], float(s)))
        return results

    def add(self, embeddings: np.ndarray, ids: List[str]):
        """Add new vectors to the index."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        embeddings = _normalize_rows(embeddings)
        offset = len(self.id_map)
        if self.index is None:
            self.embeddings = embeddings if self.embeddings is None else np.vstack([self.embeddings, embeddings])
        else:
            self.index.add(embeddings)
        for i, vid in enumerate(ids):
            self.id_map[offset + i] = vid

    def remove(self, ids: List[str]):
        """Remove vectors by ID (rebuilds index)."""
        if not ids:
            return
        keep = [(idx, vid) for idx, vid in sorted(self.id_map.items()) if vid not in set(ids)]
        if self.embeddings is not None:
            self.embeddings = self.embeddings[[idx for idx, _ in keep]]
        else:
            log.warning("remove() on FAISS index rebuilds only the id map; rebuild the index for exact deletion.")
        self.id_map = {new_idx: vid for new_idx, (_, vid) in enumerate(keep)}
