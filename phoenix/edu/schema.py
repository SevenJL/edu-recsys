"""Pydantic request/response schemas for the recommendation API."""

from typing import List, Optional
from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    """User profile sent by the caller (Java backend)."""
    user_id: str
    grade: int = Field(ge=7, le=12, description="Grade: 7-12")
    preferred_subjects: List[int] = Field(default_factory=list)
    weak_kp_ids: List[int] = Field(default_factory=list)
    strong_kp_ids: List[int] = Field(default_factory=list)


class UserHistory(BaseModel):
    """Single history record."""
    video_id: str
    subject_id: int
    kp_ids: List[int] = Field(default_factory=list)
    watch_ratio: float = Field(ge=0.0, le=1.0)
    liked: bool = False
    collected: bool = False
    shared: bool = False
    replayed: bool = False
    watch_duration_sec: float = 0.0
    quiz_after_score: Optional[float] = None
    timestamp: Optional[int] = None


class VideoCandidate(BaseModel):
    """Video candidate sent by the caller for ranking."""
    video_id: str
    title: str = ""
    subject_id: int
    grade_min: int = 7
    grade_max: int = 12
    kp_ids: List[int] = Field(default_factory=list)
    difficulty: int = Field(ge=1, le=5)
    duration_sec: int = 0
    teacher_id: str = ""
    tag_ids: List[int] = Field(default_factory=list)


class RecommendRequest(BaseModel):
    user: UserProfile
    history: List[UserHistory] = Field(default_factory=list)
    candidates: List[VideoCandidate] = Field(default_factory=list)
    top_k: int = Field(default=20, ge=1, le=200)


class Reason(BaseModel):
    type: str  # "weak", "strong", "pref"
    label: str
    kps: List[str] = Field(default_factory=list)


class RecommendItem(BaseModel):
    video_id: str
    score: float
    retrieval_score: float
    probs: dict  # action_name -> probability
    reasons: List[Reason] = Field(default_factory=list)


class RecommendResponse(BaseModel):
    results: List[RecommendItem]
    meta: dict = Field(default_factory=dict)
