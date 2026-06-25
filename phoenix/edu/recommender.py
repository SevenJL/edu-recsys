"""Recommendation orchestrator for the educational video MVP.

The default path is a deterministic rule scorer. The Phoenix model path is kept
behind an explicit availability check so untrained random weights never affect
production recommendations.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import logging
import math
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .actions import EduActionConfig

log = logging.getLogger(__name__)

ACTION_CONFIG = EduActionConfig()
EDU_ACTIONS = ACTION_CONFIG.names
EDU_SCORE_WEIGHTS = np.asarray(ACTION_CONFIG.weights, dtype=np.float32)
VALID_SCORING_MODES = {"rules", "hybrid", "model"}


class ModelUnavailableError(RuntimeError):
    """Raised when model-only inference is requested without trained assets."""


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def _as_int_set(values: Iterable[object]) -> set[int]:
    out: set[int] = set()
    for value in values or []:
        try:
            out.add(int(value))
        except (TypeError, ValueError):
            continue
    return out


def _stable_hash_int(value: object, modulus: int = 2**31 - 1) -> int:
    raw = str(value).encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, "big") % modulus


def _dedupe_candidates(candidates: List[dict]) -> Tuple[List[dict], int]:
    seen: set[str] = set()
    unique: List[dict] = []
    duplicates = 0
    for idx, candidate in enumerate(candidates):
        video_id = str(candidate.get("video_id") or f"candidate_{idx}")
        if video_id in seen:
            duplicates += 1
            continue
        seen.add(video_id)
        unique.append(candidate)
    return unique, duplicates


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
        scoring_mode: str = "hybrid",
        rule_weight: float = 0.7,
        model_weight: float = 0.3,
    ):
        del key_size, num_heads, num_layers
        if scoring_mode not in VALID_SCORING_MODES:
            raise ValueError(f"Unknown scoring mode {scoring_mode!r}; expected one of {sorted(VALID_SCORING_MODES)}")
        if candidate_len <= 0:
            raise ValueError("candidate_len must be positive")

        self.emb_size = emb_size
        self.history_len = history_len
        self.candidate_len = candidate_len
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.scoring_mode = scoring_mode
        self.rule_weight = float(rule_weight)
        self.model_weight = float(model_weight)
        self._initialized = False
        self._model_loaded = False
        self._model_unavailable_reason = "No checkpoint directory configured."

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    def initialize(self):
        """Initialize only trained model assets when explicitly available."""
        if self._initialized:
            return

        self._model_loaded = self._trained_model_assets_available()
        if self.scoring_mode == "model" and not self._model_loaded:
            raise ModelUnavailableError(self._model_unavailable_reason)

        if self._model_loaded:
            # The trained checkpoint/embedding-table contract is now explicit.
            # The actual Phoenix inference hook should be wired in v1.2.
            self._model_loaded = False
            self._model_unavailable_reason = (
                "Trained assets were found, but model inference is not wired without "
                "a versioned embedding-table contract."
            )
            if self.scoring_mode == "model":
                raise ModelUnavailableError(self._model_unavailable_reason)

        self._initialized = True
        log.info("EduRecommender ready: scoring_mode=%s, model_loaded=%s", self.scoring_mode, self._model_loaded)

    def recommend(
        self,
        user: dict,
        history: List[dict],
        candidates: List[dict],
        top_k: int = 20,
    ) -> dict:
        """Run the recommendation pipeline and return scored, sorted results."""
        if not self._initialized:
            self.initialize()

        t0 = time.time()
        warnings: List[str] = []
        unique_candidates, duplicates = _dedupe_candidates(candidates)
        if duplicates:
            warnings.append(f"Dropped {duplicates} duplicate candidate video_id values.")

        top_k = max(1, int(top_k))
        candidate_batches = math.ceil(len(unique_candidates) / self.candidate_len) if unique_candidates else 0

        if self.scoring_mode == "model":
            raise ModelUnavailableError(self._model_unavailable_reason)

        effective_mode = self.scoring_mode
        if self.scoring_mode == "hybrid" and not self._model_loaded:
            effective_mode = "rules"
            warnings.append(f"Model unavailable; using deterministic rules. {self._model_unavailable_reason}")

        scored = self._score_with_rules(user, history[: self.history_len], unique_candidates)
        scored.sort(key=lambda item: (-item["score"], -item["retrieval_score"], item["_tie_breaker"]))
        selected = scored[:top_k]

        results = []
        for item in selected:
            item.pop("_tie_breaker", None)
            item.pop("_raw_score", None)
            results.append(item)

        elapsed = round((time.time() - t0) * 1000, 2)
        return {
            "results": results,
            "meta": {
                "elapsed_ms": elapsed,
                "candidates_in": len(candidates),
                "candidates_unique": len(unique_candidates),
                "retrieved": len(scored),
                "returned": len(results),
                "scoring_mode": effective_mode,
                "model_loaded": self._model_loaded,
                "candidate_batches": candidate_batches,
                "warnings": warnings,
                "version": "1.0.0",
            },
        }

    def _trained_model_assets_available(self) -> bool:
        if self.checkpoint_dir is None:
            self._model_unavailable_reason = "No checkpoint directory configured."
            return False

        required = [
            self.checkpoint_dir / "retrieval" / "model_params.npz",
            self.checkpoint_dir / "ranker" / "model_params.npz",
            self.checkpoint_dir / "embeddings" / "embedding_tables.npz",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            self._model_unavailable_reason = "Missing trained model assets: " + ", ".join(missing)
            return False
        return True

    def _score_with_rules(self, user: dict, history: List[dict], candidates: List[dict]) -> List[dict]:
        profile = self._build_history_profile(history)
        weak_kps = _as_int_set(user.get("weak_kp_ids", []))
        strong_kps = _as_int_set(user.get("strong_kp_ids", []))
        preferred_subjects = _as_int_set(user.get("preferred_subjects", []))
        grade = int(user.get("grade") or 0)
        subject_counts = Counter(int(c.get("subject_id") or 0) for c in candidates)

        scored: List[dict] = []
        for idx, candidate in enumerate(candidates):
            probs, retrieval_score, reasons = self._rule_probs_for_candidate(
                user_grade=grade,
                candidate=candidate,
                profile=profile,
                weak_kps=weak_kps,
                strong_kps=strong_kps,
                preferred_subjects=preferred_subjects,
                subject_counts=subject_counts,
            )
            prob_values = np.asarray([probs[name] for name in EDU_ACTIONS], dtype=np.float32)
            raw_score = float(np.dot(prob_values, EDU_SCORE_WEIGHTS))
            score = round(raw_score, 4)
            video_id = str(candidate.get("video_id") or f"candidate_{idx}")

            scored.append(
                {
                    "video_id": video_id,
                    "score": score,
                    "retrieval_score": round(retrieval_score, 4),
                    "probs": {name: round(probs[name], 4) for name in EDU_ACTIONS},
                    "reasons": reasons,
                    "_raw_score": raw_score,
                    "_tie_breaker": _stable_hash_int(video_id),
                }
            )
        return scored

    def _build_history_profile(self, history: List[dict]) -> dict:
        profile = {
            "seen_video_ids": set(),
            "positive_subjects": Counter(),
            "negative_subjects": Counter(),
            "positive_kps": Counter(),
            "negative_kps": Counter(),
            "quiz_weak_kps": Counter(),
            "positive_teachers": Counter(),
            "positive_tags": Counter(),
            "avg_watch_ratio": 0.0,
            "avg_duration": 0.0,
        }
        if not history:
            return profile

        watch_ratios: List[float] = []
        durations: List[float] = []
        for event in history:
            video_id = event.get("video_id")
            if video_id:
                profile["seen_video_ids"].add(str(video_id))
            subject_id = int(event.get("subject_id") or 0)
            kp_ids = _as_int_set(event.get("kp_ids", []))
            tag_ids = _as_int_set(event.get("tag_ids", []))
            teacher_id = str(event.get("teacher_id") or "")
            watch_ratio = _clamp(float(event.get("watch_ratio") or 0.0))
            quiz_after = event.get("quiz_after_score")
            quiz_score = None if quiz_after is None else _clamp(float(quiz_after))
            watch_ratios.append(watch_ratio)
            durations.append(float(event.get("watch_duration_sec") or 0.0))

            positive = (
                watch_ratio >= 0.75
                or bool(event.get("liked"))
                or bool(event.get("collected"))
                or bool(event.get("shared"))
                or bool(event.get("replayed"))
                or (quiz_score is not None and quiz_score >= 0.75)
            )
            negative = watch_ratio < 0.2

            if positive:
                profile["positive_subjects"][subject_id] += 1
                for kp in kp_ids:
                    profile["positive_kps"][kp] += 1
                for tag in tag_ids:
                    profile["positive_tags"][tag] += 1
                if teacher_id:
                    profile["positive_teachers"][teacher_id] += 1

            if negative:
                profile["negative_subjects"][subject_id] += 1
                for kp in kp_ids:
                    profile["negative_kps"][kp] += 1

            if quiz_score is not None and quiz_score < 0.6:
                for kp in kp_ids:
                    profile["quiz_weak_kps"][kp] += 1

        profile["avg_watch_ratio"] = float(sum(watch_ratios) / len(watch_ratios))
        profile["avg_duration"] = float(sum(durations) / len(durations))
        return profile

    def _rule_probs_for_candidate(
        self,
        *,
        user_grade: int,
        candidate: dict,
        profile: dict,
        weak_kps: set[int],
        strong_kps: set[int],
        preferred_subjects: set[int],
        subject_counts: Counter,
    ) -> Tuple[Dict[str, float], float, List[dict]]:
        subject_id = int(candidate.get("subject_id") or 0)
        grade_min = int(candidate.get("grade_min") or 7)
        grade_max = int(candidate.get("grade_max") or 12)
        difficulty = int(candidate.get("difficulty") or 3)
        duration = int(candidate.get("duration_sec") or 0)
        video_id = str(candidate.get("video_id") or "")
        teacher_id = str(candidate.get("teacher_id") or "")
        candidate_kps = _as_int_set(candidate.get("kp_ids", []))
        candidate_tags = _as_int_set(candidate.get("tag_ids", []))

        probs = {
            "watch_complete": 0.48,
            "like": 0.18,
            "collect": 0.16,
            "share": 0.06,
            "replay": 0.12,
            "follow_teacher": 0.08,
            "comment": 0.07,
            "quiz_improvement": 0.42,
            "skip": 0.22,
            "not_interested": 0.12,
        }
        reasons: List[dict] = []
        affinity = 0.0

        if user_grade and grade_min <= user_grade <= grade_max:
            probs["watch_complete"] += 0.12
            probs["quiz_improvement"] += 0.08
            probs["skip"] -= 0.06
            affinity += 0.15
            reasons.append({"type": "grade", "label": "年级适配", "kps": []})
        elif user_grade:
            distance = min(abs(user_grade - grade_min), abs(user_grade - grade_max))
            penalty = min(0.32, 0.08 * distance)
            probs["watch_complete"] -= penalty
            probs["quiz_improvement"] -= penalty * 0.7
            probs["skip"] += penalty
            probs["not_interested"] += penalty * 0.8
            affinity -= penalty

        weak_overlap = candidate_kps & weak_kps
        if weak_overlap:
            lift = min(0.28, 0.12 + 0.04 * len(weak_overlap))
            probs["quiz_improvement"] += lift
            probs["collect"] += 0.08
            probs["replay"] += 0.06
            affinity += 0.3 + 0.04 * len(weak_overlap)
            reasons.append({"type": "weak", "label": "补弱", "kps": [str(kp) for kp in sorted(weak_overlap)]})

        quiz_weak_overlap = candidate_kps & set(profile["quiz_weak_kps"].keys())
        if quiz_weak_overlap:
            probs["quiz_improvement"] += 0.12
            probs["replay"] += 0.05
            affinity += 0.18
            reasons.append({"type": "quiz_weak", "label": "错题巩固", "kps": [str(kp) for kp in sorted(quiz_weak_overlap)]})

        strong_overlap = candidate_kps & strong_kps
        if strong_overlap:
            probs["watch_complete"] += 0.05
            probs["like"] += 0.04
            affinity += 0.08
            reasons.append({"type": "strong", "label": "巩固", "kps": [str(kp) for kp in sorted(strong_overlap)]})

        if subject_id in preferred_subjects:
            probs["watch_complete"] += 0.08
            probs["like"] += 0.07
            probs["skip"] -= 0.04
            affinity += 0.16
            reasons.append({"type": "pref", "label": "偏好科目", "kps": []})

        positive_subject_hits = profile["positive_subjects"][subject_id]
        negative_subject_hits = profile["negative_subjects"][subject_id]
        if positive_subject_hits:
            lift = min(0.12, 0.03 * positive_subject_hits)
            probs["watch_complete"] += lift
            probs["like"] += lift * 0.7
            affinity += lift
        if negative_subject_hits:
            penalty = min(0.16, 0.04 * negative_subject_hits)
            probs["skip"] += penalty
            probs["not_interested"] += penalty * 0.7
            affinity -= penalty

        positive_kp_hits = sum(profile["positive_kps"][kp] for kp in candidate_kps)
        negative_kp_hits = sum(profile["negative_kps"][kp] for kp in candidate_kps)
        if positive_kp_hits:
            lift = min(0.12, 0.025 * positive_kp_hits)
            probs["watch_complete"] += lift
            probs["collect"] += lift
            affinity += lift
        if negative_kp_hits:
            penalty = min(0.18, 0.04 * negative_kp_hits)
            probs["skip"] += penalty
            probs["not_interested"] += penalty
            affinity -= penalty

        if teacher_id and profile["positive_teachers"][teacher_id]:
            probs["follow_teacher"] += 0.12
            probs["watch_complete"] += 0.04
            affinity += 0.08

        positive_tag_hits = sum(profile["positive_tags"][tag] for tag in candidate_tags)
        if positive_tag_hits:
            lift = min(0.1, 0.025 * positive_tag_hits)
            probs["watch_complete"] += lift
            probs["like"] += lift
            affinity += lift

        expected_difficulty = self._expected_difficulty(user_grade, weak_overlap)
        difficulty_gap = abs(difficulty - expected_difficulty)
        if difficulty_gap == 0:
            probs["quiz_improvement"] += 0.08
            probs["skip"] -= 0.03
            affinity += 0.08
        elif difficulty_gap >= 2:
            probs["quiz_improvement"] -= 0.08
            probs["skip"] += 0.08
            probs["not_interested"] += 0.04
            affinity -= 0.08

        if duration:
            if 420 <= duration <= 1800:
                probs["watch_complete"] += 0.07
                probs["skip"] -= 0.04
                affinity += 0.05
            elif duration > 2700:
                probs["watch_complete"] -= 0.1
                probs["skip"] += 0.1
                affinity -= 0.07
            elif duration < 180:
                probs["quiz_improvement"] -= 0.05
                affinity -= 0.03

        if video_id in profile["seen_video_ids"]:
            probs["watch_complete"] -= 0.22
            probs["quiz_improvement"] -= 0.12
            probs["skip"] += 0.22
            probs["not_interested"] += 0.16
            affinity -= 0.35
            reasons.append({"type": "seen", "label": "已看降权", "kps": []})

        rarity = 1.0 / max(1, subject_counts[subject_id])
        probs["comment"] += min(0.04, rarity * 0.04)
        affinity += min(0.04, rarity * 0.04)

        for action in probs:
            probs[action] = _clamp(probs[action])
        retrieval_score = _clamp((affinity + 0.5) / 1.5)
        return probs, retrieval_score, reasons

    @staticmethod
    def _expected_difficulty(user_grade: int, weak_overlap: set[int]) -> int:
        if user_grade <= 8:
            base = 2
        elif user_grade <= 10:
            base = 3
        else:
            base = 4
        if weak_overlap:
            base = max(2, base - 1)
        return int(max(1, min(5, base)))
