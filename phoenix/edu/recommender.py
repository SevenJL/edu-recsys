"""
Recommendation orchestrator: retrieval + ranking pipeline.

Takes JSON input, runs Two-Tower retrieval (FAISS) then Grok Transformer ranking,
returns scored + ranked results.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from grok import TransformerConfig
from recsys_model import (
    EDU_ACTIONS,
    EDU_NUM_ACTIONS,
    EDU_SCORE_WEIGHTS,
    EDU_POSITIVE_INDICES,
    EDU_NEGATIVE_INDICES,
    EDU_NUM_CONTINUOUS,
    HashConfig,
    PhoenixModelConfig,
    RecsysBatch,
    RecsysEmbeddings,
)
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    ModelRunner,
    RecsysInferenceRunner,
    RetrievalModelRunner,
    RecsysRetrievalInferenceRunner,
    load_model_params,
    load_embedding_table,
)
from .index import AnnIndex

log = logging.getLogger(__name__)


class EduRecommender:
    """End-to-end recommendation engine for educational videos."""

    def __init__(
        self,
        emb_size: int = 128,
        key_size: int = 32,
        num_heads: int = 4,
        num_layers: int = 4,
        history_len: int = 128,
        candidate_len: int = 32,
        checkpoint_dir: Optional[str] = None,
    ):
        self.emb_size = emb_size
        self.history_len = history_len
        self.candidate_len = candidate_len

        # Build transformer config (shared by retrieval + ranking)
        self.tx_cfg = TransformerConfig(
            emb_size=emb_size,
            key_size=key_size,
            num_q_heads=num_heads,
            num_kv_heads=num_heads,
            num_layers=num_layers,
            widening_factor=2.0,
            attn_output_multiplier=0.125,
        )

        # hash params (simplified: same for user/item/author)
        self.hash_scales = np.array([2654435761, 3141592653], dtype=np.int64)
        self.hash_biases = np.array([123456789, 987654321], dtype=np.int64)
        self.hash_modulus = 2**31 - 1

        # Build hash config
        self.hash_cfg = HashConfig(
            num_user_hashes=2, num_item_hashes=2, num_author_hashes=2,
            num_subject_hashes=2, num_kp_hashes=2, num_tag_hashes=2,
        )

        # State
        self._retrieval_model = None
        self._ranking_model = None
        self._ret_runner = None
        self._rank_runner = None
        self._initialized = False
        self.checkpoint_dir = checkpoint_dir

    def initialize(self):
        if self._initialized:
            return
        log.info("Initializing models (emb=%d, layers=%d, heads=%d)...",
                 self.emb_size, self.tx_cfg.num_layers, self.tx_cfg.num_q_heads)

        # Retrieval model
        ret_cfg = PhoenixRetrievalModelConfig(
            model=self.tx_cfg, emb_size=self.emb_size,
            history_seq_len=self.history_len, candidate_seq_len=self.candidate_len,
            hash_config=self.hash_cfg,
        )
        ret_runner = RetrievalModelRunner(ret_cfg)
        self._ret_runner = RecsysRetrievalInferenceRunner(ret_runner, "retrieval")
        self._ret_runner.initialize()
        if self.checkpoint_dir:
            ret_path = f"{self.checkpoint_dir}/retrieval/model_params.npz"
            self._ret_runner.params = load_model_params(ret_path)

        # Ranking model
        rank_cfg = PhoenixModelConfig(
            model=self.tx_cfg, emb_size=self.emb_size,
            num_actions=EDU_NUM_ACTIONS, num_continuous_actions=EDU_NUM_CONTINUOUS,
            history_seq_len=self.history_len, candidate_seq_len=self.candidate_len,
            hash_config=self.hash_cfg,
        )
        rank_runner = ModelRunner(rank_cfg)
        self._rank_runner = RecsysInferenceRunner(rank_runner, "ranking")
        self._rank_runner.initialize()
        if self.checkpoint_dir:
            rank_path = f"{self.checkpoint_dir}/ranker/model_params.npz"
            self._rank_runner.params = load_model_params(rank_path)

        self._initialized = True
        log.info("Models ready (retrieval + ranking)")

    def recommend(
        self,
        user: dict,
        history: List[dict],
        candidates: List[dict],
        top_k: int = 20,
    ) -> dict:
        """Run full recommendation pipeline.

        Args:
            user: dict with user_id, grade, preferred_subjects, weak_kp_ids, strong_kp_ids
            history: list of history dicts
            candidates: list of candidate dicts
            top_k: number of results to return

        Returns:
            dict with results and meta
        """
        if not self._initialized:
            self.initialize()

        t0 = time.time()

        # ── Hash helpers ──
        def _h(ids, vocab_size):
            ids = np.asarray(ids, dtype=np.int64).ravel()
            out = np.empty((len(ids), 2), dtype=np.int32)
            for i in range(len(ids)):
                for j in range(2):
                    raw = int((int(ids[i]) * int(self.hash_scales[j]) +
                               int(self.hash_biases[j])) % int(self.hash_modulus))
                    out[i, j] = 0 if ids[i] == 0 else int((raw % (vocab_size - 1)) + 1)
            return out

        EMB = self.emb_size
        user_vocab = 10000; item_vocab = 1000000; author_vocab = 1000000
        subj_vocab = 32; kp_vocab = 256; tag_vocab = 64

        uid = int(hash(str(user.get("user_id", ""))) % (user_vocab - 1) + 1) if user.get("user_id") else 1
        user_hashes = _h(np.array([uid], dtype=np.int64), user_vocab)

        # ── Build history ──
        S = self.history_len
        hist_post_h = np.zeros((1, S, 2), dtype=np.int32)
        hist_auth_h = np.zeros((1, S, 2), dtype=np.int32)
        hist_subj_h = np.zeros((1, S, 2), dtype=np.int32)
        hist_kp_h = np.zeros((1, S, 2), dtype=np.int32)
        hist_tag_h = np.zeros((1, S, 2), dtype=np.int32)
        hist_acts = np.zeros((1, S, EDU_NUM_ACTIONS), dtype=np.float32)
        hist_surf = np.zeros((1, S), dtype=np.int32)

        for i, h in enumerate(history[:S]):
            vid = int(hash(str(h.get("video_id", ""))) % (item_vocab - 1) + 1)
            tid = int(hash(str(h.get("teacher_id", "0"))) % (author_vocab - 1) + 1)
            hist_post_h[0, i] = _h(np.array([vid], dtype=np.int64), item_vocab)
            hist_auth_h[0, i] = _h(np.array([tid], dtype=np.int64), author_vocab)
            hist_subj_h[0, i] = _h(np.array([h.get("subject_id", 0)], dtype=np.int64), subj_vocab)
            kps = h.get("kp_ids", [])
            if kps:
                hist_kp_h[0, i] = _h(np.array([kps[0]], dtype=np.int64), kp_vocab)
            tags = h.get("tag_ids", [])
            if tags:
                hist_tag_h[0, i] = _h(np.array([tags[0]], dtype=np.int64), tag_vocab)
            # Actions: watch is always "1", others depend on data
            hist_acts[0, i, 0] = h.get("watch_ratio", 0)  # watch_complete
            hist_acts[0, i, 1] = float(h.get("liked", False))
            hist_acts[0, i, 2] = float(h.get("collected", False))
            hist_acts[0, i, 3] = float(h.get("shared", False))
            hist_acts[0, i, 4] = float(h.get("replayed", False))
            hist_acts[0, i, 8] = 1.0 if h.get("watch_ratio", 1) < 0.1 else 0.0  # skip

        # ── Build candidates ──
        N = min(len(candidates), self.candidate_len)
        c_post_h = np.zeros((1, self.candidate_len, 2), dtype=np.int32)
        c_auth_h = np.zeros((1, self.candidate_len, 2), dtype=np.int32)
        c_subj_h = np.zeros((1, self.candidate_len, 2), dtype=np.int32)
        c_kp_h = np.zeros((1, self.candidate_len, 2), dtype=np.int32)
        c_tag_h = np.zeros((1, self.candidate_len, 2), dtype=np.int32)
        c_diff = np.zeros((1, self.candidate_len), dtype=np.int32)
        c_grad = np.zeros((1, self.candidate_len), dtype=np.int32)
        c_surf = np.zeros((1, self.candidate_len), dtype=np.int32)

        for i, c in enumerate(candidates[:self.candidate_len]):
            vid = int(hash(str(c.get("video_id", ""))) % (item_vocab - 1) + 1)
            tid = int(hash(str(c.get("teacher_id", "0"))) % (author_vocab - 1) + 1)
            c_post_h[0, i] = _h(np.array([vid], dtype=np.int64), item_vocab)
            c_auth_h[0, i] = _h(np.array([tid], dtype=np.int64), author_vocab)
            c_subj_h[0, i] = _h(np.array([c.get("subject_id", 0)], dtype=np.int64), subj_vocab)
            kps = c.get("kp_ids", [])
            if kps:
                c_kp_h[0, i] = _h(np.array([kps[0]], dtype=np.int64), kp_vocab)
            tags = c.get("tag_ids", [])
            if tags:
                c_tag_h[0, i] = _h(np.array([tags[0]], dtype=np.int64), tag_vocab)
            c_diff[0, i] = c.get("difficulty", 2)
            c_grad[0, i] = c.get("grade_min", 7)

        # ── Retrieval stage ──
        batch = RecsysBatch(
            user_hashes=jnp.asarray(user_hashes),
            history_post_hashes=jnp.asarray(hist_post_h),
            history_author_hashes=jnp.asarray(hist_auth_h),
            history_actions=jnp.asarray(hist_acts),
            history_product_surface=jnp.asarray(hist_surf),
            candidate_post_hashes=jnp.asarray(c_post_h),
            candidate_author_hashes=jnp.asarray(c_auth_h),
            candidate_product_surface=jnp.asarray(c_surf),
            history_subject_hashes=jnp.asarray(hist_subj_h),
            candidate_subject_hashes=jnp.asarray(c_subj_h),
            history_kp_ids=jnp.asarray(hist_kp_h),
            candidate_kp_ids=jnp.asarray(c_kp_h),
            history_tag_hashes=jnp.asarray(hist_tag_h),
            candidate_tag_hashes=jnp.asarray(c_tag_h),
            candidate_difficulty=jnp.asarray(c_diff),
            candidate_grade=jnp.asarray(c_grad),
        )

        # Random embeddings for init (use pre-loaded if checkpoint available)
        emb = np.random.default_rng(42).normal(0, 0.02, (1, 2, EMB)).astype(np.float32)
        emb_batch = RecsysEmbeddings(
            user_embeddings=jnp.asarray(emb),
            history_post_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, S, 2, EMB)).astype(np.float32)),
            candidate_post_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, self.candidate_len, 2, EMB)).astype(np.float32)),
            history_author_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, S, 2, EMB)).astype(np.float32)),
            candidate_author_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, self.candidate_len, 2, EMB)).astype(np.float32)),
            history_subject_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, S, 2, EMB)).astype(np.float32)),
            candidate_subject_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, self.candidate_len, 2, EMB)).astype(np.float32)),
            history_kp_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, S, 2, EMB)).astype(np.float32)),
            candidate_kp_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, self.candidate_len, 2, EMB)).astype(np.float32)),
            history_tag_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, S, 2, EMB)).astype(np.float32)),
            candidate_tag_embeddings=jnp.asarray(
                np.random.default_rng(42).normal(0, 0.02, (1, self.candidate_len, 2, EMB)).astype(np.float32)),
        )

        # Encode user
        user_repr = self._ret_runner.encode_user(batch, emb_batch)

        # Encode candidates
        cand_repr = self._ret_runner.encode_candidates(batch, emb_batch)

        # Build FAISS index for retrieval
        idx = AnnIndex(dim=EMB, max_candidates=10000)
        idx.build(np.asarray(cand_repr[0, :N, :]), [c.get("video_id", f"v_{i}") for i, c in enumerate(candidates)])

        # Search
        top_results = idx.search(np.asarray(user_repr[0]), min(top_k * 2, N))

        # ── Ranking stage ──
        out = self._rank_runner.rank(batch, emb_batch)
        probs = jax.nn.sigmoid(out.logits)

        # ── Build response ──
        results = []
        weak_kps = set(user.get("weak_kp_ids", []))
        strong_kps = set(user.get("strong_kp_ids", []))
        pref_subjs = set(user.get("preferred_subjects", []))

        for rank_i, (vid, ret_score) in enumerate(top_results[:top_k]):
            c = next((c for c in candidates if c.get("video_id") == vid), None)
            if c is None:
                continue

            # Compute per-action scores from the candidate batch position
            ci = next((i for i, cc in enumerate(candidates[:self.candidate_len]) if cc.get("video_id") == vid), 0)
            p = {EDU_ACTIONS[j]: float(probs[0, ci, j]) for j in range(EDU_NUM_ACTIONS)}
            score = float(np.dot(list(p.values()), EDU_SCORE_WEIGHTS))

            reasons = []
            c_kps = set(c.get("kp_ids", []))
            if c_kps & weak_kps:
                reasons.append({"type": "weak", "label": "补弱", "kps": list(c_kps & weak_kps)})
            if c_kps & strong_kps:
                reasons.append({"type": "strong", "label": "巩固", "kps": list(c_kps & strong_kps)})
            if c.get("subject_id") in pref_subjs:
                reasons.append({"type": "pref", "label": "偏好科目"})

            results.append({
                "video_id": vid,
                "score": round(score, 4),
                "retrieval_score": round(ret_score, 4),
                "probs": {k: round(v, 4) for k, v in p.items()},
                "reasons": reasons,
            })

        elapsed = round((time.time() - t0) * 1000, 2)
        return {
            "results": results,
            "meta": {
                "elapsed_ms": elapsed,
                "candidates_in": len(candidates),
                "retrieved": len(top_results),
                "returned": len(results),
                "version": "1.0.0",
            },
        }
