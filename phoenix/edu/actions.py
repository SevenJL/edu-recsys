"""Educational action types and scoring configuration."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class EduActionConfig:
    """10 educational engagement actions with scoring weights.

    Positive: watch_complete, like, collect, share, replay, follow_teacher, comment, quiz_improvement
    Negative: skip, not_interested
    """
    names: List[str] = field(default_factory=lambda: [
        "watch_complete",
        "like",
        "collect",
        "share",
        "replay",
        "follow_teacher",
        "comment",
        "quiz_improvement",
        "skip",
        "not_interested",
    ])

    weights: List[float] = field(default_factory=lambda: [
        1.0,   # watch_complete — 完播
        0.5,   # like — 点赞
        0.7,   # collect — 收藏
        0.3,   # share — 分享
        0.6,   # replay — 重播
        0.4,   # follow_teacher — 关注老师
        0.3,   # comment — 评论
        1.2,   # quiz_improvement — 做题进步 (核心教育指标)
        -0.5,  # skip — 快速跳过
        -0.8,  # not_interested — 不感兴趣
    ])

    @property
    def n_actions(self) -> int:
        return len(self.names)

    @property
    def positive_indices(self) -> List[int]:
        return [0, 1, 2, 3, 4, 5, 6, 7]

    @property
    def negative_indices(self) -> List[int]:
        return [8, 9]
