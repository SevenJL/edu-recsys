# Copyright 2026 X.AI Corp.
# Modified: Educational video retrieval — expanded CandidateTower

import logging
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp

from grok import TransformerConfig, Transformer
from recsys_model import (
    HashConfig,
    RecsysBatch,
    RecsysEmbeddings,
    block_history_reduce,
    block_user_reduce,
    EDU_NUM_ACTIONS,
)

logger = logging.getLogger(__name__)
EPS = 1e-12
INF = 1e12


class RetrievalOutput(NamedTuple):
    user_representation: jax.Array
    top_k_indices: jax.Array
    top_k_scores: jax.Array


@dataclass
class CandidateTower(hk.Module):
    """Candidate tower: projects video features to L2-normalized embedding space.

    Input: concatenated [video_content, teacher, subject, grade, kp_pool, difficulty, tag_pool]
    Output: L2-normalized candidate representation
    """
    emb_size: int
    enable_linear_proj: bool = True
    name: Optional[str] = None

    def __call__(self, post_author_embedding: jax.Array) -> jax.Array:
        if not self.enable_linear_proj:
            candidate_representation = jnp.mean(post_author_embedding, axis=-2)
            candidate_norm_sq = jnp.sum(candidate_representation**2, axis=-1, keepdims=True)
            candidate_norm = jnp.sqrt(jnp.maximum(candidate_norm_sq, EPS))
            return (candidate_representation / candidate_norm).astype(post_author_embedding.dtype)

        if len(post_author_embedding.shape) == 4:
            B, C, _, _ = post_author_embedding.shape
            post_author_embedding = jnp.reshape(post_author_embedding, (B, C, -1))
        else:
            B, _, _ = post_author_embedding.shape
            post_author_embedding = jnp.reshape(post_author_embedding, (B, -1))

        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        proj_1 = hk.get_parameter(
            "candidate_tower_projection_1",
            [post_author_embedding.shape[-1], self.emb_size * 2],
            dtype=jnp.float32, init=embed_init)
        proj_2 = hk.get_parameter(
            "candidate_tower_projection_2",
            [self.emb_size * 2, self.emb_size],
            dtype=jnp.float32, init=embed_init)

        hidden = jnp.dot(post_author_embedding.astype(proj_1.dtype), proj_1)
        hidden = jax.nn.silu(hidden)
        candidate_embeddings = jnp.dot(hidden.astype(proj_2.dtype), proj_2)

        candidate_norm_sq = jnp.sum(candidate_embeddings**2, axis=-1, keepdims=True)
        candidate_norm = jnp.sqrt(jnp.maximum(candidate_norm_sq, EPS))
        return (candidate_embeddings / candidate_norm).astype(post_author_embedding.dtype)


@dataclass
class PhoenixRetrievalModelConfig:
    model: TransformerConfig
    emb_size: int
    history_seq_len: int = 128
    candidate_seq_len: int = 32
    name: Optional[str] = None
    fprop_dtype: Any = jnp.bfloat16
    hash_config: HashConfig = None  # type: ignore
    product_surface_vocab_size: int = 16
    enable_linear_proj: bool = True
    # Educational feature sizes
    subject_vocab_size: int = 32
    kp_vocab_size: int = 256
    tag_vocab_size: int = 64
    difficulty_vocab_size: int = 8
    grade_vocab_size: int = 16
    num_actions: int = EDU_NUM_ACTIONS
    _initialized: bool = False

    def __post_init__(self):
        if self.hash_config is None:
            self.hash_config = HashConfig()

    def initialize(self):
        self._initialized = True
        return self

    def make(self):
        if not self._initialized:
            logger.warning(f"PhoenixRetrievalModel {self.name} is not initialized. Initializing.")
            self.initialize()
        return PhoenixRetrievalModel(model=self.model.make(), config=self, fprop_dtype=self.fprop_dtype)


@dataclass
class PhoenixRetrievalModel(hk.Module):
    """Two-tower retrieval model with educational feature support."""
    model: Transformer
    config: PhoenixRetrievalModelConfig
    fprop_dtype: Any = jnp.bfloat16
    name: Optional[str] = None

    def _get_action_embeddings(self, actions: jax.Array) -> jax.Array:
        config = self.config; _, _, num_actions = actions.shape; D = config.emb_size
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        action_projection = hk.get_parameter(
            "action_projection", [num_actions, D], dtype=jnp.float32, init=embed_init)
        actions_signed = (2 * actions - 1).astype(jnp.float32)
        action_emb = jnp.dot(actions_signed.astype(action_projection.dtype), action_projection)
        valid_mask = jnp.any(actions, axis=-1, keepdims=True)
        return (action_emb * valid_mask).astype(self.fprop_dtype)

    def _single_hot_to_embeddings(self, input: jax.Array, vocab_size: int, emb_size: int,
                                   name: str) -> jax.Array:
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        embedding_table = hk.get_parameter(
            name, [vocab_size, emb_size], dtype=jnp.float32, init=embed_init)
        input_one_hot = jax.nn.one_hot(input, vocab_size)
        return jnp.dot(input_one_hot, embedding_table).astype(self.fprop_dtype)

    def build_user_representation(
        self, batch: RecsysBatch, recsys_embeddings: RecsysEmbeddings,
    ) -> Tuple[jax.Array, jax.Array]:
        config = self.config; hash_config = config.hash_config
        history_product_surface_embeddings = self._single_hot_to_embeddings(
            batch.history_product_surface, config.product_surface_vocab_size,
            config.emb_size, "product_surface_embedding_table")
        history_actions_embeddings = self._get_action_embeddings(batch.history_actions)

        user_embeddings, user_padding_mask = block_user_reduce(
            batch.user_hashes, recsys_embeddings.user_embeddings,
            hash_config.num_user_hashes, config.emb_size, 1.0)

        history_embeddings, history_padding_mask = block_history_reduce(
            batch.history_post_hashes, recsys_embeddings.history_post_embeddings,
            recsys_embeddings.history_author_embeddings,
            history_product_surface_embeddings, history_actions_embeddings,
            hash_config.num_item_hashes, hash_config.num_author_hashes, 1.0,
            history_subject_embeddings=recsys_embeddings.history_subject_embeddings,
            history_kp_embeddings=recsys_embeddings.history_kp_embeddings,
            history_tag_embeddings=recsys_embeddings.history_tag_embeddings,
            num_subject_hashes=hash_config.num_subject_hashes,
            num_kp_hashes=hash_config.num_kp_hashes,
            num_tag_hashes=hash_config.num_tag_hashes)

        embeddings = jnp.concatenate([user_embeddings, history_embeddings], axis=1)
        padding_mask = jnp.concatenate([user_padding_mask, history_padding_mask], axis=1)
        model_output = self.model(
            embeddings.astype(self.fprop_dtype), padding_mask, candidate_start_offset=None)
        user_outputs = model_output.embeddings
        mask_float = padding_mask.astype(jnp.float32)[:, :, None]
        user_embeddings_masked = user_outputs * mask_float
        user_embedding_sum = jnp.sum(user_embeddings_masked, axis=1)
        mask_sum = jnp.sum(mask_float, axis=1)
        user_representation = user_embedding_sum / jnp.maximum(mask_sum, 1.0)
        user_norm_sq = jnp.sum(user_representation**2, axis=-1, keepdims=True)
        user_norm = jnp.sqrt(jnp.maximum(user_norm_sq, EPS))
        return user_representation / user_norm, user_norm

    def build_candidate_representation(
        self, batch: RecsysBatch, recsys_embeddings: RecsysEmbeddings,
    ) -> Tuple[jax.Array, jax.Array]:
        """Build candidate representations with expanded educational features."""
        config = self.config
        candidate_post_embeddings = recsys_embeddings.candidate_post_embeddings
        candidate_author_embeddings = recsys_embeddings.candidate_author_embeddings

        # Concatenate all educational features along the hash axis (dim 2)
        parts = [candidate_post_embeddings, candidate_author_embeddings]
        if recsys_embeddings.candidate_subject_embeddings is not None:
            parts.append(recsys_embeddings.candidate_subject_embeddings)
        if recsys_embeddings.candidate_kp_embeddings is not None:
            parts.append(recsys_embeddings.candidate_kp_embeddings)
        if recsys_embeddings.candidate_tag_embeddings is not None:
            parts.append(recsys_embeddings.candidate_tag_embeddings)
        post_author_embedding = jnp.concatenate(parts, axis=2)

        candidate_tower = CandidateTower(
            emb_size=config.emb_size, enable_linear_proj=config.enable_linear_proj)
        candidate_representation = candidate_tower(post_author_embedding)
        candidate_padding_mask = (batch.candidate_post_hashes[:, :, 0] != 0).astype(jnp.bool_)
        return candidate_representation, candidate_padding_mask

    def __call__(
        self, batch: RecsysBatch, recsys_embeddings: RecsysEmbeddings,
        corpus_embeddings: jax.Array, top_k: int,
        corpus_mask: Optional[jax.Array] = None,
    ) -> RetrievalOutput:
        user_representation, _ = self.build_user_representation(batch, recsys_embeddings)
        top_k_indices, top_k_scores = self._retrieve_top_k(
            user_representation, corpus_embeddings, top_k, corpus_mask)
        return RetrievalOutput(
            user_representation=user_representation,
            top_k_indices=top_k_indices, top_k_scores=top_k_scores)

    def _retrieve_top_k(
        self, user_representation: jax.Array, corpus_embeddings: jax.Array,
        top_k: int, corpus_mask: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array]:
        scores = jnp.matmul(user_representation, corpus_embeddings.T)
        if corpus_mask is not None:
            scores = jnp.where(corpus_mask[None, :], scores, -INF)
        return jax.lax.top_k(scores, top_k)
