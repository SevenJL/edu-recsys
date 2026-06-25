# Phoenix — Educational Recommendation

Adapted from X.AI Phoenix for K12 educational video recommendation.

## Core Models

- `grok.py` — Grok-1 Transformer (RMSNorm, RoPE, GQA)
- `recsys_model.py` — Ranking model with candidate isolation attention, 10 educational actions
- `recsys_retrieval_model.py` — Two-tower retrieval with expanded educational features
- `runners.py` — Model inference wrappers

## Service Layer

- `edu/schema.py` — Pydantic request/response models
- `edu/recommender.py` — End-to-end recommendation pipeline
- `edu/index.py` — FAISS ANN index for retrieval
- `edu/service.py` — FastAPI application
- `server.py` — uvicorn entry point

## Development

```bash
pip install -e .
python server.py --reload
python run_pipeline.py  # CLI demo
```
