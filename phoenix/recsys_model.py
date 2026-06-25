# Copyright 2026 X.AI Corp.
# Modified: Educational video recommendation adaptation
#
# Licensed under the Apache License, Version 2.0 (the "License");

import logging
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp

from grok import (
    TransformerConfig,
    Transformer,
    layer_norm,
    right_anchored_rope_positions,
)

logger = logging.getLogger(__name__)

POST_AGE_MAX_MINUTES = 4800


def compute_post_age_bucket(
    impr_ts_sec: jax.Array,
    post_creation_ts_sec: jax.Array,
    granularity_mins: int = 60,
) -> jax.Array:
    num_normal_buckets = POST_AGE_MAX_MINUTES // granularity_mins
    overflow_bucket = num_normal_buckets + 1
    post_age_minutes = (impr_ts_sec - post_creation_ts_sec) // 60
    bucket = (post_age_minutes // granularity_mins) + 1
    bucket = jnp.clip(bucket, 0, overflow_bucket)
    bucket = jnp.where(
        (post_age_minutes < 0) | (impr_ts_sec == 0) | (post_creation_ts_sec == 0), 0, bucket
    )
    return bucket.astype(jnp.int32)


@dataclass
class NormConfig:
    norm_scale: float = 30.0
    use_log: bool = False


@dataclass
class ContinuousActionConfig:
    loss_weight: float = 0.0
    loss_type: str = "mae"
    tweedie_power: float = 1.5
    norm_config: NormConfig = None  # type: ignore

    def __post_init__(self):
        if self.norm_config is None:
            self.norm_config = NormConfig()


def normalize_continuous_value(values: jnp.ndarray, config: NormConfig) -> jnp.ndarray:
    values_clamped = jnp.clip(values, 0.0, config.norm_scale)
    if config.use_log:
        return jnp.log1p(values_clamped) / jnp.log1p(config.norm_scale)
    else:
        return values_clamped / config.norm_scale


@dataclass
class HashConfig:
    num_user_hashes: int = 2
    num_item_hashes: int = 2
    num_author_hashes: int = 2
    num_subject_hashes: int = 2
    num_kp_hashes: int = 2
    num_tag_hashes: int = 2
    num_ip_hashes: int = 0


# ── Educational action types (10 actions replacing Twitter's 19) ──

EDU_ACTIONS = [
    "watch_complete",       # 0: 完播
    "like",                 # 1: 点赞
    "collect",              # 2: 收藏
    "share",                # 3: 分享
    "replay",               # 4: 重播
    "follow_teacher",       # 5: 关注老师
    "comment",              # 6: 评论
    "quiz_improvement",     # 7: 做题进步 (核心教育指标)
    "skip",                 # 8: 快速跳过 (负反馈)
    "not_interested",       # 9: 不感兴趣 (负反馈)
]

# Scoring weights — analogous to Phoenix weighted scorer
EDU_SCORE_WEIGHTS = [1.0, 0.5, 0.7, 0.3, 0.6, 0.4, 0.3, 1.2, -0.5, -0.8]
EDU_POSITIVE_INDICES = [0, 1, 2, 3, 4, 5, 6, 7]
EDU_NEGATIVE_INDICES = [8, 9]
EDU_NUM_ACTIONS = len(EDU_ACTIONS)
EDU_NUM_CONTINUOUS = 6  # dwell_time, quiz_score, video_watch_ratio, scroll_depth, +2 reserved


@dataclass
class RecsysEmbeddings:
    user_embeddings: jax.typing.ArrayLike
    history_post_embeddings: jax.typing.ArrayLike
    candidate_post_embeddings: jax.typing.ArrayLike
    history_author_embeddings: jax.typing.ArrayLike
    candidate_author_embeddings: jax.typing.ArrayLike
    # Educational feature embeddings
    history_subject_embeddings: Optional[jax.typing.ArrayLike] = None
    candidate_subject_embeddings: Optional[jax.typing.ArrayLike] = None
    history_kp_embeddings: Optional[jax.typing.ArrayLike] = None
    candidate_kp_embeddings: Optional[jax.typing.ArrayLike] = None
    history_tag_embeddings: Optional[jax.typing.ArrayLike] = None
    candidate_tag_embeddings: Optional[jax.typing.ArrayLike] = None
    user_ip_embeddings: Optional[jax.typing.ArrayLike] = None


class RecsysModelOutput(NamedTuple):
    logits: jax.Array
    continuous_preds: Optional[jax.Array] = None


class RecsysBatch(NamedTuple):
    user_hashes: jax.typing.ArrayLike
    history_post_hashes: jax.typing.ArrayLike
    history_author_hashes: jax.typing.ArrayLike
    history_actions: jax.typing.ArrayLike
    history_product_surface: jax.typing.ArrayLike
    candidate_post_hashes: jax.typing.ArrayLike
    candidate_author_hashes: jax.typing.ArrayLike
    candidate_product_surface: jax.typing.ArrayLike
    # Educational features
    history_subject_hashes: Optional[jax.typing.ArrayLike] = None
    candidate_subject_hashes: Optional[jax.typing.ArrayLike] = None
    history_kp_ids: Optional[jax.typing.ArrayLike] = None  # [B, S, max_kps] multi-hot
    candidate_kp_ids: Optional[jax.typing.ArrayLike] = None  # [B, C, max_kps]
    history_tag_hashes: Optional[jax.typing.ArrayLike] = None
    candidate_tag_hashes: Optional[jax.typing.ArrayLike] = None
    candidate_difficulty: Optional[jax.typing.ArrayLike] = None  # [B, C]
    candidate_grade: Optional[jax.typing.ArrayLike] = None  # [B, C]
    history_continuous_actions: Optional[jax.typing.ArrayLike] = None
    candidate_impr_ts: Optional[jax.typing.ArrayLike] = None
    candidate_post_creation_ts: Optional[jax.typing.ArrayLike] = None
    user_ip_hashes: Optional[jax.typing.ArrayLike] = None


def block_user_reduce(
    user_hashes: jnp.ndarray, user_embeddings: jnp.ndarray,
    num_user_hashes: int, emb_size: int, embed_init_scale: float = 1.0,
    *, user_ip_embeddings: Optional[jnp.ndarray] = None, num_ip_hashes: int = 0,
) -> Tuple[jax.Array, jax.Array]:
    B = user_embeddings.shape[0]; D = emb_size
    user_embedding = user_embeddings.reshape((B, 1, num_user_hashes * D))
    embed_init = hk.initializers.VarianceScaling(embed_init_scale, mode="fan_out")
    proj_mat_1 = hk.get_parameter(
        "proj_mat_1", [num_user_hashes * D, D], dtype=jnp.float32,
        init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
    )
    user_embedding = jnp.dot(user_embedding.astype(proj_mat_1.dtype), proj_mat_1).astype(
        user_embeddings.dtype)
    if user_ip_embeddings is not None and num_ip_hashes > 0:
        ip_emb = user_ip_embeddings.reshape((B, num_ip_hashes, D))
        ip_emb = jnp.sum(ip_emb, axis=1, keepdims=True)
        user_embedding = user_embedding + ip_emb
    user_padding_mask = (user_hashes[:, 0] != 0).reshape(B, 1).astype(jnp.bool_)
    return user_embedding, user_padding_mask


def block_history_reduce(
    history_post_hashes, history_post_embeddings, history_author_embeddings,
    history_product_surface_embeddings, history_actions_embeddings,
    num_item_hashes, num_author_hashes, embed_init_scale=1.0,
    *, history_continuous_embeddings=None, history_post_age_embeddings=None,
    history_subject_embeddings=None, history_kp_embeddings=None,
    history_tag_embeddings=None, num_subject_hashes=2, num_kp_hashes=2, num_tag_hashes=2,
) -> Tuple[jax.Array, jax.Array]:
    B, S, _, D = history_post_embeddings.shape
    parts = [
        history_post_embeddings.reshape((B, S, num_item_hashes * D)),
        history_author_embeddings.reshape((B, S, num_author_hashes * D)),
        history_actions_embeddings,
        history_product_surface_embeddings,
    ]
    if history_subject_embeddings is not None:
        parts.append(history_subject_embeddings.reshape((B, S, num_subject_hashes * D)))
    if history_kp_embeddings is not None:
        parts.append(history_kp_embeddings.reshape((B, S, num_kp_hashes * D)))
    if history_tag_embeddings is not None:
        parts.append(history_tag_embeddings.reshape((B, S, num_tag_hashes * D)))
    if history_continuous_embeddings is not None:
        parts.append(history_continuous_embeddings)
    if history_post_age_embeddings is not None:
        parts.append(history_post_age_embeddings)

    post_author_embedding = jnp.concatenate(parts, axis=-1)
    embed_init = hk.initializers.VarianceScaling(embed_init_scale, mode="fan_out")
    proj_mat_3 = hk.get_parameter(
        "proj_mat_3", [post_author_embedding.shape[-1], D], dtype=jnp.float32,
        init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
    )
    history_embedding = jnp.dot(post_author_embedding.astype(proj_mat_3.dtype), proj_mat_3).astype(
        post_author_embedding.dtype)
    history_padding_mask = (history_post_hashes[:, :, 0] != 0).reshape(B, S)
    return history_embedding, history_padding_mask


def block_candidate_reduce(
    candidate_post_hashes, candidate_post_embeddings, candidate_author_embeddings,
    candidate_product_surface_embeddings, num_item_hashes, num_author_hashes,
    embed_init_scale=1.0,
    *, candidate_post_age_embeddings=None,
    candidate_subject_embeddings=None, candidate_kp_embeddings=None,
    candidate_tag_embeddings=None, candidate_difficulty_embeddings=None,
    candidate_grade_embeddings=None,
    num_subject_hashes=2, num_kp_hashes=2, num_tag_hashes=2,
) -> Tuple[jax.Array, jax.Array]:
    B, C, _, D = candidate_post_embeddings.shape
    parts = [
        candidate_post_embeddings.reshape((B, C, num_item_hashes * D)),
        candidate_author_embeddings.reshape((B, C, num_author_hashes * D)),
        candidate_product_surface_embeddings,
    ]
    if candidate_subject_embeddings is not None:
        parts.append(candidate_subject_embeddings.reshape((B, C, num_subject_hashes * D)))
    if candidate_kp_embeddings is not None:
        parts.append(candidate_kp_embeddings.reshape((B, C, num_kp_hashes * D)))
    if candidate_tag_embeddings is not None:
        parts.append(candidate_tag_embeddings.reshape((B, C, num_tag_hashes * D)))
    if candidate_difficulty_embeddings is not None:
        parts.append(candidate_difficulty_embeddings)
    if candidate_grade_embeddings is not None:
        parts.append(candidate_grade_embeddings)
    if candidate_post_age_embeddings is not None:
        parts.append(candidate_post_age_embeddings)

    post_author_embedding = jnp.concatenate(parts, axis=-1)
    embed_init = hk.initializers.VarianceScaling(embed_init_scale, mode="fan_out")
    proj_mat_2 = hk.get_parameter(
        "proj_mat_2", [post_author_embedding.shape[-1], D], dtype=jnp.float32,
        init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
    )
    candidate_embedding = jnp.dot(
        post_author_embedding.astype(proj_mat_2.dtype), proj_mat_2
    ).astype(post_author_embedding.dtype)
    candidate_padding_mask = (candidate_post_hashes[:, :, 0] != 0).reshape(B, C).astype(jnp.bool_)
    return candidate_embedding, candidate_padding_mask


@dataclass
class PhoenixModelConfig:
    model: TransformerConfig
    emb_size: int
    num_actions: int = EDU_NUM_ACTIONS
    history_seq_len: int = 128
    candidate_seq_len: int = 32
    name: Optional[str] = None
    fprop_dtype: Any = jnp.bfloat16
    hash_config: HashConfig = None  # type: ignore
    product_surface_vocab_size: int = 16
    post_age_granularity_mins: int = 60
    num_continuous_actions: int = EDU_NUM_CONTINUOUS
    continuous_action_hidden_dim: int = 64
    continuous_action_config: ContinuousActionConfig = None  # type: ignore
    use_ip_address: bool = False
    right_anchored_rope: bool = False
    mask_neg_feedback_on_negatives: bool = True
    # Educational feature vocab sizes
    subject_vocab_size: int = 32
    kp_vocab_size: int = 256
    tag_vocab_size: int = 64
    difficulty_vocab_size: int = 8
    grade_vocab_size: int = 16
    max_kps_per_item: int = 8
    _initialized: bool = False

    def __post_init__(self):
        if self.hash_config is None:
            self.hash_config = HashConfig()
        if self.continuous_action_config is None:
            self.continuous_action_config = ContinuousActionConfig()

    @property
    def post_age_vocab_size(self) -> int:
        return (POST_AGE_MAX_MINUTES // self.post_age_granularity_mins) + 2

    def initialize(self):
        self._initialized = True
        return self

    def make(self):
        if not self._initialized:
            logger.warning(f"PhoenixModel {self.name} is not initialized. Initializing.")
            self.initialize()
        return PhoenixModel(model=self.model.make(), config=self, fprop_dtype=self.fprop_dtype)


@dataclass
class PhoenixModel(hk.Module):
    model: Transformer
    config: PhoenixModelConfig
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

    def _get_unembedding(self) -> jax.Array:
        config = self.config
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        return hk.get_parameter(
            "unembeddings", [config.emb_size, config.num_actions],
            dtype=jnp.float32, init=embed_init)

    def _get_continuous_head(self) -> jax.Array:
        config = self.config
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        return hk.get_parameter(
            "continuous_unembeddings", [config.emb_size, config.num_continuous_actions],
            dtype=jnp.float32, init=embed_init)

    def _project_continuous_value_to_embedding(
        self, values: jnp.ndarray, D: int, param_name: str, norm_config: NormConfig,
        hidden_dim: int = 64,
    ) -> jax.Array:
        values_normalized = normalize_continuous_value(values, norm_config)
        values_expanded = values_normalized[..., None]
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        proj1 = hk.get_parameter(
            f"{param_name}_proj1", [1, hidden_dim], dtype=jnp.float32,
            init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T)
        hidden = jnp.dot(values_expanded.astype(proj1.dtype), proj1)
        hidden = jax.nn.gelu(hidden)
        proj2 = hk.get_parameter(
            f"{param_name}_proj2", [hidden_dim, D], dtype=jnp.float32,
            init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T)
        return jnp.dot(hidden, proj2).astype(self.fprop_dtype)

    def build_inputs(
        self, batch: RecsysBatch, recsys_embeddings: RecsysEmbeddings,
    ) -> Tuple[jax.Array, jax.Array, int]:
        config = self.config; hash_config = config.hash_config

        history_product_surface_embeddings = self._single_hot_to_embeddings(
            batch.history_product_surface, config.product_surface_vocab_size,
            config.emb_size, "product_surface_embedding_table")
        candidate_product_surface_embeddings = self._single_hot_to_embeddings(
            batch.candidate_product_surface, config.product_surface_vocab_size,
            config.emb_size, "product_surface_embedding_table")

        history_actions_embeddings = self._get_action_embeddings(batch.history_actions)

        B_size = batch.history_product_surface.shape[0]
        S_size = batch.history_product_surface.shape[1]
        if batch.history_continuous_actions is not None:
            dwell_values = batch.history_continuous_actions[:, :, 0]
        else:
            dwell_values = jnp.zeros((B_size, S_size), dtype=jnp.float32)
        history_continuous_embeddings = self._project_continuous_value_to_embedding(
            dwell_values, config.emb_size, "history_dwell_time",
            config.continuous_action_config.norm_config, config.continuous_action_hidden_dim)

        user_embeddings, user_padding_mask = block_user_reduce(
            batch.user_hashes, recsys_embeddings.user_embeddings,
            hash_config.num_user_hashes, config.emb_size, 1.0,
            user_ip_embeddings=recsys_embeddings.user_ip_embeddings,
            num_ip_hashes=hash_config.num_ip_hashes)

        history_embeddings, history_padding_mask = block_history_reduce(
            batch.history_post_hashes, recsys_embeddings.history_post_embeddings,
            recsys_embeddings.history_author_embeddings,
            history_product_surface_embeddings, history_actions_embeddings,
            hash_config.num_item_hashes, hash_config.num_author_hashes, 1.0,
            history_continuous_embeddings=history_continuous_embeddings,
            history_subject_embeddings=recsys_embeddings.history_subject_embeddings,
            history_kp_embeddings=recsys_embeddings.history_kp_embeddings,
            history_tag_embeddings=recsys_embeddings.history_tag_embeddings,
            num_subject_hashes=hash_config.num_subject_hashes,
            num_kp_hashes=hash_config.num_kp_hashes,
            num_tag_hashes=hash_config.num_tag_hashes)

        # Candidate difficulty & grade embeddings
        candidate_difficulty_embeddings = None
        if batch.candidate_difficulty is not None:
            candidate_difficulty_embeddings = self._single_hot_to_embeddings(
                batch.candidate_difficulty, config.difficulty_vocab_size,
                config.emb_size, "difficulty_embedding_table")
        candidate_grade_embeddings = None
        if batch.candidate_grade is not None:
            candidate_grade_embeddings = self._single_hot_to_embeddings(
                batch.candidate_grade, config.grade_vocab_size,
                config.emb_size, "grade_embedding_table")

        C_size = batch.candidate_product_surface.shape[1]
        if batch.candidate_impr_ts is not None and batch.candidate_post_creation_ts is not None:
            post_age_buckets = compute_post_age_bucket(
                batch.candidate_impr_ts, batch.candidate_post_creation_ts,
                config.post_age_granularity_mins)
        else:
            post_age_buckets = jnp.zeros((B_size, C_size), dtype=jnp.int32)
        candidate_post_age_embeddings = self._single_hot_to_embeddings(
            post_age_buckets, config.post_age_vocab_size,
            config.emb_size, "post_age_embedding_table")

        candidate_embeddings, candidate_padding_mask = block_candidate_reduce(
            batch.candidate_post_hashes, recsys_embeddings.candidate_post_embeddings,
            recsys_embeddings.candidate_author_embeddings,
            candidate_product_surface_embeddings,
            hash_config.num_item_hashes, hash_config.num_author_hashes, 1.0,
            candidate_post_age_embeddings=candidate_post_age_embeddings,
            candidate_subject_embeddings=recsys_embeddings.candidate_subject_embeddings,
            candidate_kp_embeddings=recsys_embeddings.candidate_kp_embeddings,
            candidate_tag_embeddings=recsys_embeddings.candidate_tag_embeddings,
            candidate_difficulty_embeddings=candidate_difficulty_embeddings,
            candidate_grade_embeddings=candidate_grade_embeddings,
            num_subject_hashes=hash_config.num_subject_hashes,
            num_kp_hashes=hash_config.num_kp_hashes,
            num_tag_hashes=hash_config.num_tag_hashes)

        embeddings = jnp.concatenate(
            [user_embeddings, history_embeddings, candidate_embeddings], axis=1)
        padding_mask = jnp.concatenate(
            [user_padding_mask, history_padding_mask, candidate_padding_mask], axis=1)
        candidate_start_offset = user_padding_mask.shape[1] + history_padding_mask.shape[1]
        return embeddings.astype(self.fprop_dtype), padding_mask, candidate_start_offset

    def __call__(
        self, batch: RecsysBatch, recsys_embeddings: RecsysEmbeddings,
    ) -> RecsysModelOutput:
        embeddings, padding_mask, candidate_start_offset = self.build_inputs(
            batch, recsys_embeddings)
        positions = None
        if self.config.right_anchored_rope:
            positions = right_anchored_rope_positions(
                padding_mask, history_seq_len=self.config.history_seq_len,
                num_user_prefix_tokens=1)
        model_output = self.model(
            embeddings, padding_mask, candidate_start_offset=candidate_start_offset,
            positions=positions)
        out_embeddings = model_output.embeddings
        out_embeddings = layer_norm(out_embeddings)
        candidate_embeddings = out_embeddings[:, candidate_start_offset:, :]
        unembeddings = self._get_unembedding()
        logits = jnp.dot(candidate_embeddings.astype(unembeddings.dtype), unembeddings)
        logits = logits.astype(self.fprop_dtype)
        continuous_mat = self._get_continuous_head()
        continuous_logits = jnp.dot(
            candidate_embeddings.astype(continuous_mat.dtype), continuous_mat)
        continuous_preds = jax.nn.sigmoid(continuous_logits).astype(self.fprop_dtype)
        return RecsysModelOutput(logits=logits, continuous_preds=continuous_preds)
