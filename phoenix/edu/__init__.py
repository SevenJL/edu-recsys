# edu/__init__.py
# Educational recommendation module
from .actions import EduActionConfig
from .schema import RecommendRequest, RecommendResponse, VideoCandidate, UserHistory, UserProfile
from .index import AnnIndex
from .recommender import EduRecommender
