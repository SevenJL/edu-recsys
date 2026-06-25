# Copyright 2026 X.AI Corp.
# Modified: Educational actions (10 types: watch/like/collect/quiz_improvement/skip...)

import functools
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, NamedTuple, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import TrainingState
from recsys_model import (
    EDU_ACTIONS,
    EDU_NUM_ACTIONS,
    EDU_SCORE_WEIGHTS,
    EDU_POSITIVE_INDICES,
    EDU_NEGATIVE_INDICES,
    EDU_NUM_CONTINUOUS,
    PhoenixModelConfig,
    RecsysBatch,
    RecsysEmbeddings,
    RecsysModelOutput,
)
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from recsys_retrieval_model import RetrievalOutput as ModelRetrievalOutput

rank_logger = logging.getLogger("rank")

# ── Training state ─────────────────────────────────────────────────────

class TrainingState(NamedTuple):
    params: hk.Params


# ── Model loading ──────────────────────────────────────────────────────

def load_model_params(checkpoint_path: str) -> hk.Params:
    data = np.load(checkpoint_path, allow_pickle=True)
    params: dict = {}
    for key in data.files:
        parts = key.split("/")
        module_path = "/".join(parts[:-1])
        param_name = parts[-1]
        params.setdefault(module_path, {})[param_name] = jnp.array(data[key])
    return hk.data_structures.to_haiku_dict(params)


def load_embedding_table(path: str) -> np.ndarray:
    return dict(np.load(path))


# ── Educational action config ──────────────────────────────────────────

ACTIONS: List[str] = EDU_ACTIONS
SCORE_WEIGHTS: List[float] = EDU_SCORE_WEIGHTS
POSITIVE_INDICES: List[int] = EDU_POSITIVE_INDICES
NEGATIVE_FEEDBACK_INDICES: List[int] = EDU_NEGATIVE_INDICES

CONTINUOUS_ACTIONS: List[str] = [
    "dwell_time",
    "quiz_score",           # 做题正确率 (核心教育特征)
    "video_watch_ratio",    # 视频观看比例
    "scroll_depth",         # 滚动深度
    "reserved_1",
    "reserved_2",
]


# ── Dummy data helpers ─────────────────────────────────────────────────

def create_dummy_batch_from_config(
    hash_config, history_len, num_candidates, num_actions, batch_size=1,
) -> RecsysBatch:
    return RecsysBatch(
        user_hashes=np.zeros((batch_size, hash_config.num_user_hashes), dtype=np.int32),
        history_post_hashes=np.zeros(
            (batch_size, history_len, hash_config.num_item_hashes), dtype=np.int32),
        history_author_hashes=np.zeros(
            (batch_size, history_len, hash_config.num_author_hashes), dtype=np.int32),
        history_actions=np.zeros((batch_size, history_len, num_actions), dtype=np.float32),
        history_product_surface=np.zeros((batch_size, history_len), dtype=np.int32),
        candidate_post_hashes=np.zeros(
            (batch_size, num_candidates, hash_config.num_item_hashes), dtype=np.int32),
        candidate_author_hashes=np.zeros(
            (batch_size, num_candidates, hash_config.num_author_hashes), dtype=np.int32),
        candidate_product_surface=np.zeros((batch_size, num_candidates), dtype=np.int32),
    )


def create_dummy_embeddings_from_config(
    hash_config, emb_size, history_len, num_candidates, batch_size=1,
) -> RecsysEmbeddings:
    return RecsysEmbeddings(
        user_embeddings=np.zeros((batch_size, hash_config.num_user_hashes, emb_size), dtype=np.float32),
        history_post_embeddings=np.zeros(
            (batch_size, history_len, hash_config.num_item_hashes, emb_size), dtype=np.float32),
        candidate_post_embeddings=np.zeros(
            (batch_size, num_candidates, hash_config.num_item_hashes, emb_size), dtype=np.float32),
        history_author_embeddings=np.zeros(
            (batch_size, history_len, hash_config.num_author_hashes, emb_size), dtype=np.float32),
        candidate_author_embeddings=np.zeros(
            (batch_size, num_candidates, hash_config.num_author_hashes, emb_size), dtype=np.float32),
    )


# ── Model Runners ──────────────────────────────────────────────────────

@dataclass
class BaseModelRunner(ABC):
    bs_per_device: float = 2.0
    rng_seed: int = 42

    @property
    @abstractmethod
    def model(self) -> Any: pass

    @property
    def _model_name(self) -> str: return "model"

    @abstractmethod
    def make_forward_fn(self): pass

    def initialize(self):
        self.model.initialize()
        self.model.fprop_dtype = jnp.bfloat16
        num_local_gpus = len(jax.local_devices())
        self.batch_size = max(1, int(self.bs_per_device * num_local_gpus))
        rank_logger.info(f"Initializing {self._model_name}...")
        self.forward = self.make_forward_fn()


@dataclass
class BaseInferenceRunner(ABC):
    name: str

    @property
    @abstractmethod
    def runner(self) -> BaseModelRunner: pass

    def _get_num_actions(self) -> int:
        model_config = self.runner.model
        return model_config.num_actions if hasattr(model_config, "num_actions") else EDU_NUM_ACTIONS

    def create_dummy_batch(self, batch_size=1) -> RecsysBatch:
        mc = self.runner.model
        return create_dummy_batch_from_config(
            mc.hash_config, mc.history_seq_len, mc.candidate_seq_len,
            self._get_num_actions(), batch_size)

    def create_dummy_embeddings(self, batch_size=1) -> RecsysEmbeddings:
        mc = self.runner.model
        return create_dummy_embeddings_from_config(
            mc.hash_config, mc.emb_size, mc.history_seq_len,
            mc.candidate_seq_len, batch_size)

    @abstractmethod
    def initialize(self): pass


class RankingOutput(NamedTuple):
    scores: jax.Array
    ranked_indices: jax.Array
    p_watch_complete: jax.Array
    p_like: jax.Array
    p_collect: jax.Array
    p_share: jax.Array
    p_replay: jax.Array
    p_follow_teacher: jax.Array
    p_comment: jax.Array
    p_quiz_improvement: jax.Array
    p_skip: jax.Array
    p_not_interested: jax.Array
    continuous_preds: Optional[jax.Array] = None


@dataclass
class ModelRunner(BaseModelRunner):
    _model: PhoenixModelConfig = None  # type: ignore

    def __init__(self, model: PhoenixModelConfig, bs_per_device=2.0, rng_seed=42):
        self._model = model; self.bs_per_device = bs_per_device; self.rng_seed = rng_seed

    @property
    def model(self) -> PhoenixModelConfig: return self._model

    @property
    def _model_name(self) -> str: return "ranking model"

    def make_forward_fn(self):
        def forward(batch: RecsysBatch, e: RecsysEmbeddings):
            return self.model.make()(batch, e)
        return hk.transform(forward)

    def init(self, rng, data, embeddings) -> TrainingState:
        rng, init_rng = jax.random.split(rng)
        return TrainingState(params=self.forward.init(init_rng, data, embeddings))

    def load_or_init(self, init_data, init_embeddings, checkpoint_path=None):
        if checkpoint_path: return TrainingState(params=load_model_params(checkpoint_path))
        return self.init(jax.random.PRNGKey(self.rng_seed), init_data, init_embeddings)


@dataclass
class RecsysInferenceRunner(BaseInferenceRunner):
    _runner: ModelRunner

    def __init__(self, runner: ModelRunner, name: str): self.name = name; self._runner = runner

    @property
    def runner(self) -> ModelRunner: return self._runner

    def initialize(self):
        runner = self.runner
        dummy_batch = self.create_dummy_batch(1)
        dummy_embeddings = self.create_dummy_embeddings(1)
        runner.initialize()
        state = runner.load_or_init(dummy_batch, dummy_embeddings)
        self.params = state.params

        @functools.lru_cache
        def model(): return runner.model.make()

        def hk_forward(batch, e) -> RecsysModelOutput:
            return model()(batch, e)

        def hk_rank_candidates(batch, e) -> RankingOutput:
            output = hk_forward(batch, e)
            probs = jax.nn.sigmoid(output.logits)
            ranked_indices = jnp.argsort(-probs[:, :, 0], axis=-1)
            return RankingOutput(
                scores=probs, ranked_indices=ranked_indices,
                p_watch_complete=probs[:,:,0], p_like=probs[:,:,1],
                p_collect=probs[:,:,2], p_share=probs[:,:,3],
                p_replay=probs[:,:,4], p_follow_teacher=probs[:,:,5],
                p_comment=probs[:,:,6], p_quiz_improvement=probs[:,:,7],
                p_skip=probs[:,:,8], p_not_interested=probs[:,:,9],
                continuous_preds=output.continuous_preds)

        rank_ = hk.without_apply_rng(hk.transform(hk_rank_candidates))
        self.rank_candidates = rank_.apply

    def rank(self, batch, e) -> RankingOutput:
        return self.rank_candidates(self.params, batch, e)


# ── Retrieval runners ──────────────────────────────────────────────────

class RetrievalOutput(NamedTuple):
    user_representation: jax.Array
    top_k_indices: jax.Array
    top_k_scores: jax.Array


@dataclass
class RetrievalModelRunner(BaseModelRunner):
    _model: PhoenixRetrievalModelConfig = None  # type: ignore

    def __init__(self, model: PhoenixRetrievalModelConfig, bs_per_device=2.0, rng_seed=42):
        self._model = model; self.bs_per_device = bs_per_device; self.rng_seed = rng_seed

    @property
    def model(self) -> PhoenixRetrievalModelConfig: return self._model

    @property
    def _model_name(self) -> str: return "retrieval model"

    def make_forward_fn(self):
        def forward(batch, e, corpus_emb, top_k) -> ModelRetrievalOutput:
            model = self.model.make()
            out = model(batch, e, corpus_emb, top_k)
            model.build_candidate_representation(batch, e)
            return out
        return hk.transform(forward)

    def init(self, rng, data, e, corpus_emb, top_k) -> TrainingState:
        rng, init_rng = jax.random.split(rng)
        return TrainingState(params=self.forward.init(init_rng, data, e, corpus_emb, top_k))

    def load_or_init(self, init_data, init_e, corpus_emb, top_k):
        return self.init(jax.random.PRNGKey(self.rng_seed), init_data, init_e, corpus_emb, top_k)


@dataclass
class RecsysRetrievalInferenceRunner(BaseInferenceRunner):
    _runner: RetrievalModelRunner = None  # type: ignore
    corpus_embeddings: jax.Array | None = None
    corpus_post_ids: jax.Array | None = None

    def __init__(self, runner: RetrievalModelRunner, name: str):
        self.name = name; self._runner = runner
        self.corpus_embeddings = None; self.corpus_post_ids = None

    @property
    def runner(self) -> RetrievalModelRunner: return self._runner

    def initialize(self):
        runner = self.runner
        dummy_batch = self.create_dummy_batch(1)
        dummy_embeddings = self.create_dummy_embeddings(1)
        dummy_corpus = jnp.zeros((10, runner.model.emb_size))
        runner.initialize()
        state = runner.load_or_init(dummy_batch, dummy_embeddings, dummy_corpus, 5)
        self.params = state.params

        @functools.lru_cache
        def model(): return runner.model.make()

        def hk_encode_user(batch, e) -> jax.Array:
            rep, _ = model().build_user_representation(batch, e); return rep

        def hk_encode_candidates(batch, e) -> jax.Array:
            rep, _ = model().build_candidate_representation(batch, e); return rep

        def hk_retrieve(batch, e, corpus_emb, top_k) -> RetrievalOutput:
            return model()(batch, e, corpus_emb, top_k)

        encode_user_ = hk.without_apply_rng(hk.transform(hk_encode_user))
        encode_candidates_ = hk.without_apply_rng(hk.transform(hk_encode_candidates))
        retrieve_ = hk.without_apply_rng(hk.transform(hk_retrieve))

        self.encode_user_fn = encode_user_.apply
        self.encode_candidates_fn = encode_candidates_.apply
        self.retrieve_fn = retrieve_.apply

    def encode_user(self, batch, e) -> jax.Array:
        return self.encode_user_fn(self.params, batch, e)

    def encode_candidates(self, batch, e) -> jax.Array:
        return self.encode_candidates_fn(self.params, batch, e)

    def set_corpus(self, corpus_embeddings, corpus_post_ids):
        self.corpus_embeddings = corpus_embeddings
        self.corpus_post_ids = corpus_post_ids

    def retrieve(self, batch, e, top_k=100, corpus_embeddings=None) -> RetrievalOutput:
        if corpus_embeddings is None: corpus_embeddings = self.corpus_embeddings
        return self.retrieve_fn(self.params, batch, e, corpus_embeddings, top_k)
