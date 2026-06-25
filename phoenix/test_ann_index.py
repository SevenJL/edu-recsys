import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edu.index import AnnIndex


def test_ann_index_numpy_fallback_searches_by_inner_product(monkeypatch):
    import edu.index as index_mod

    monkeypatch.setattr(index_mod, "faiss", None)
    index = AnnIndex(dim=3)
    index.build(
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.8, 0.1, 0.0],
            ],
            dtype=np.float32,
        ),
        ["a", "b", "c"],
    )

    results = index.search(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), 2)

    assert [video_id for video_id, _ in results] == ["a", "c"]
    assert results[0][1] >= results[1][1]


def test_ann_index_rejects_id_embedding_shape_mismatch():
    index = AnnIndex(dim=2)
    try:
        index.build(np.zeros((1, 2), dtype=np.float32), ["a", "b"])
    except ValueError as exc:
        assert "Shape mismatch" in str(exc)
    else:
        raise AssertionError("Expected a shape mismatch error")
