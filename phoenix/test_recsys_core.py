import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
hk = pytest.importorskip("haiku")

from grok import make_recsys_attn_mask
from recsys_retrieval_model import CandidateTower


def test_recsys_attention_mask_keeps_candidates_isolated():
    # Sequence: [user, h1, h2, c1, c2, c3]
    mask = make_recsys_attn_mask(seq_len=6, candidate_start_offset=3)
    mask_2d = np.asarray(mask[0, 0])

    expected = np.asarray(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 0, 1, 0],
            [1, 1, 1, 0, 0, 1],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(mask_2d, expected)


def test_candidate_tower_output_shape_and_normalization():
    def forward(x):
        return CandidateTower(emb_size=16)(x)

    transformed = hk.without_apply_rng(hk.transform(forward))
    rng = jax.random.PRNGKey(42)
    x = jax.random.normal(rng, (2, 8, 4, 16))

    params = transformed.init(rng, x)
    output = transformed.apply(params, x)

    assert output.shape == (2, 8, 16)
    norms = jnp.linalg.norm(output, axis=-1)
    np.testing.assert_allclose(np.asarray(norms), np.ones((2, 8)), rtol=1e-5, atol=1e-5)
