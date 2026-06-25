import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edu.recommender import EduRecommender, ModelUnavailableError
from edu.schema import RecommendResponse


def make_user():
    return {
        "user_id": "u_001",
        "grade": 9,
        "preferred_subjects": [1, 2],
        "weak_kp_ids": [3, 4],
        "strong_kp_ids": [8],
    }


def make_history():
    return [
        {
            "video_id": "seen_good",
            "subject_id": 1,
            "kp_ids": [3],
            "watch_ratio": 0.95,
            "liked": True,
            "collected": True,
            "shared": False,
            "replayed": False,
            "watch_duration_sec": 900,
            "quiz_after_score": 0.82,
        },
        {
            "video_id": "seen_bad",
            "subject_id": 5,
            "kp_ids": [9],
            "watch_ratio": 0.05,
            "liked": False,
            "collected": False,
            "shared": False,
            "replayed": False,
            "watch_duration_sec": 20,
            "quiz_after_score": 0.3,
        },
    ]


def make_candidate(i, **overrides):
    candidate = {
        "video_id": f"v_{i:04d}",
        "title": f"video {i}",
        "subject_id": 1 + (i % 6),
        "grade_min": 7,
        "grade_max": 12,
        "kp_ids": [1 + (i % 10)],
        "difficulty": 3,
        "duration_sec": 900,
        "teacher_id": f"t_{i % 5}",
        "tag_ids": [1 + (i % 4)],
    }
    candidate.update(overrides)
    return candidate


def test_empty_candidates_returns_empty_results():
    rec = EduRecommender()
    resp = rec.recommend(make_user(), make_history(), [], top_k=20)
    assert resp["results"] == []
    assert resp["meta"]["returned"] == 0
    assert resp["meta"]["candidate_batches"] == 0


def test_many_candidates_are_sorted_and_deterministic():
    rec = EduRecommender()
    candidates = [make_candidate(i) for i in range(500)]

    first = rec.recommend(make_user(), make_history(), candidates, top_k=20)
    second = rec.recommend(make_user(), make_history(), candidates, top_k=20)

    assert first["results"] == second["results"]
    assert len(first["results"]) == 20
    scores = [item["score"] for item in first["results"]]
    assert scores == sorted(scores, reverse=True)
    assert first["meta"]["scoring_mode"] == "rules"
    assert first["meta"]["candidate_batches"] == 16
    assert first["meta"]["model_loaded"] is False


def test_33_candidates_no_shape_mismatch_regression():
    rec = EduRecommender()
    resp = rec.recommend(make_user(), make_history(), [make_candidate(i) for i in range(33)], top_k=10)
    assert len(resp["results"]) == 10
    assert resp["meta"]["retrieved"] == 33


def test_duplicate_video_ids_are_dropped():
    rec = EduRecommender()
    candidates = [
        make_candidate(1, video_id="dup", kp_ids=[3]),
        make_candidate(2, video_id="dup", kp_ids=[4]),
        make_candidate(3, video_id="unique", kp_ids=[5]),
    ]
    resp = rec.recommend(make_user(), make_history(), candidates, top_k=10)
    assert [item["video_id"] for item in resp["results"]].count("dup") == 1
    assert resp["meta"]["candidates_in"] == 3
    assert resp["meta"]["candidates_unique"] == 2
    assert resp["meta"]["warnings"][0].startswith("Dropped 1 duplicate")


def test_weak_kp_reason_is_schema_valid_string_list():
    rec = EduRecommender(scoring_mode="rules")
    resp = rec.recommend(
        make_user(),
        [],
        [make_candidate(1, video_id="weak", subject_id=1, kp_ids=[3])],
        top_k=1,
    )
    validated = RecommendResponse(**resp)
    weak_reason = next(reason for reason in validated.results[0].reasons if reason.type == "weak")
    assert weak_reason.kps == ["3"]


def test_grade_fit_beats_grade_mismatch_when_other_features_match():
    rec = EduRecommender(scoring_mode="rules")
    candidates = [
        make_candidate(1, video_id="bad_grade", subject_id=1, kp_ids=[3], grade_min=11, grade_max=12),
        make_candidate(2, video_id="good_grade", subject_id=1, kp_ids=[3], grade_min=7, grade_max=10),
    ]
    resp = rec.recommend(make_user(), [], candidates, top_k=2)
    assert resp["results"][0]["video_id"] == "good_grade"


def test_seen_video_is_downranked_when_other_features_match():
    rec = EduRecommender(scoring_mode="rules")
    history = [
        {
            "video_id": "seen",
            "subject_id": 1,
            "kp_ids": [3],
            "watch_ratio": 0.9,
            "liked": True,
            "collected": False,
            "shared": False,
            "replayed": False,
            "watch_duration_sec": 900,
            "quiz_after_score": 0.9,
        }
    ]
    candidates = [
        make_candidate(1, video_id="seen", subject_id=1, kp_ids=[3]),
        make_candidate(2, video_id="fresh", subject_id=1, kp_ids=[3]),
    ]
    resp = rec.recommend(make_user(), history, candidates, top_k=2)
    assert resp["results"][0]["video_id"] == "fresh"


def test_model_mode_requires_trained_assets():
    rec = EduRecommender(scoring_mode="model")
    with pytest.raises(ModelUnavailableError):
        rec.recommend(make_user(), make_history(), [make_candidate(1)], top_k=1)
