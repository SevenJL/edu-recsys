"""
FAISS ANN index for candidate retrieval.

- <= 10K candidates: IndexFlatIP (exact dot-product, ~0.1ms)
- > 10K: IndexHNSWFlat (graph-based approximate, ~1ms)
- Supports: build, search, add, remove
"""

import logging
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

log = logging.getLogger(__name__)


class AnnIndex:
    """FAISS wrapper for approximate nearest neighbor search (inner product)."""

    def __init__(self, dim: int = 64, max_candidates: int = 10000):
        self.dim = dim
        self.max_candidates = max_candidates
        self.index: Optional[faiss.Index] = None
        self.id_map: Dict[int, str] = {}  # internal_idx -> video_id
        self._built = False

    def build(self, embeddings: np.ndarray, ids: List[str]):
        """Build index from embeddings and IDs."""
        N = len(ids)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape[0] != N:
            raise ValueError(f"Shape mismatch: {embeddings.shape[0]} vs {len(ids)}")

        if N <= self.max_candidates:
            self.index = faiss.IndexFlatIP(self.dim)
        else:
            # HNSW: 32 connections per node, good recall/speed tradeoff
            self.index = faiss.IndexHNSWFlat(self.dim, 32)
            log.info("[FAISS] Using HNSW index for %d candidates", N)

        faiss.normalize_L2(embeddings)  # for cosine similarity via inner product
        self.index.add(embeddings)
        self.id_map = {i: vid for i, vid in enumerate(ids)}
        self._built = True
        log.info("[FAISS] Index built: %d vectors, dim=%d", N, self.dim)

    def search(self, query: np.ndarray, k: int) -> List[Tuple[str, float]]:
        """Search top-k nearest neighbors. query: [D] or [1, D]."""
        if not self._built:
            raise RuntimeError("Index not built. Call build() first.")
        if query.ndim == 1:
            query = query.reshape(1, -1)
        query = np.asarray(query, dtype=np.float32)
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, k)
        results = []
        for i, s in zip(indices[0], scores[0]):
            if i >= 0 and i < len(self.id_map):
                results.append((self.id_map[i], float(s)))
        return results

    def add(self, embeddings: np.ndarray, ids: List[str]):
        """Add new vectors to the index."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings)
        offset = len(self.id_map)
        self.index.add(embeddings)
        for i, vid in enumerate(ids):
            self.id_map[offset + i] = vid

    def remove(self, ids: List[str]):
        """Remove vectors by ID (rebuilds index)."""
        for vid in ids:
            for idx, v in list(self.id_map.items()):
                if v == vid:
                    del self.id_map[idx]
        self.index.remove_ids(np.array([i for i in list(self.id_map.keys()) if i not in self.id_map], dtype=np.int64))
