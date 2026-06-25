"""FastAPI service endpoints for educational video recommendation."""

import logging
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schema import RecommendRequest, RecommendResponse
from .recommender import EduRecommender

log = logging.getLogger("api")

# Global recommender instance (initialized on first request / startup)
_rec: Optional[EduRecommender] = None


def _get_rec() -> EduRecommender:
    global _rec
    if _rec is None:
        _rec = EduRecommender(
            emb_size=128,
            key_size=32,
            num_heads=4,
            num_layers=4,
            history_len=128,
            candidate_len=32,
            checkpoint_dir=os.getenv("EDU_RECSYS_CHECKPOINT_DIR"),
            scoring_mode=os.getenv("EDU_RECSYS_MODE", "hybrid"),
        )
        _rec.initialize()
    return _rec


def create_app() -> FastAPI:
    app = FastAPI(
        title="Educational Video Recommendation API",
        description="Two-Tower Retrieval (FAISS) + Grok Transformer Ranking",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": "1.0.0"}

    @app.post("/api/v1/recommend", response_model=RecommendResponse)
    async def recommend(req: RecommendRequest):
        log.info("Request: user=%s, history=%d, candidates=%d, top_k=%d",
                 req.user.user_id, len(req.history), len(req.candidates), req.top_k)
        try:
            rec = _get_rec()
            result = rec.recommend(
                user=req.user.model_dump(),
                history=[h.model_dump() for h in req.history],
                candidates=[c.model_dump() for c in req.candidates],
                top_k=req.top_k,
            )
            log.info("Response: %d results in %s ms", len(result["results"]), result["meta"]["elapsed_ms"])
            return RecommendResponse(**result)
        except Exception as e:
            log.exception("Recommendation failed")
            raise HTTPException(status_code=500, detail=str(e))

    return app
