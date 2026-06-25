import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from edu import service
from edu.service import create_app


def make_candidate(i):
    return {
        "video_id": f"v_{i:04d}",
        "subject_id": 1 + (i % 4),
        "grade_min": 7,
        "grade_max": 12,
        "kp_ids": [3 if i == 10 else 20 + (i % 10)],
        "difficulty": 3,
        "duration_sec": 900,
        "teacher_id": f"t_{i % 7}",
        "tag_ids": [1, 2],
    }


def test_http_recommend_handles_500_candidates(monkeypatch):
    monkeypatch.setenv("EDU_RECSYS_MODE", "hybrid")
    service._rec = None
    client = TestClient(create_app())

    response = client.post(
        "/api/v1/recommend",
        json={
            "user": {
                "user_id": "u_001",
                "grade": 9,
                "preferred_subjects": [1],
                "weak_kp_ids": [3],
                "strong_kp_ids": [8],
            },
            "history": [],
            "candidates": [make_candidate(i) for i in range(500)],
            "top_k": 20,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 20
    assert body["meta"]["candidates_in"] == 500
    assert body["meta"]["scoring_mode"] == "rules"
    scores = [item["score"] for item in body["results"]]
    assert scores == sorted(scores, reverse=True)
