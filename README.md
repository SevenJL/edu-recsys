# 🎓 edu-recsys

> K12 Educational Video Recommendation Microservice  
> Adapted from [X.AI Phoenix](https://github.com/xai-org/x-algorithm) (Apache 2.0) — the open-source Twitter/X "For You" algorithm.

[English](#english) | [中文](README.zh-CN.md)

---

## What is this?

A **stateless Python microservice** that scores and ranks educational videos using the same **Two-Tower Retrieval + Grok-1 Transformer Ranking** architecture that powers X.com's feed. Your Java backend sends user profiles + video candidates as JSON, and gets back a ranked, scored, and explained recommendation list in ~5ms.

```
┌──────────────┐   POST /api/v1/recommend    ┌──────────────────────┐
│  Java (PG)   │ ──────────────────────────> │  edu-recsys (Python) │
│  User + Quiz │  {user, history, candidates} │  ├─ Grok-1 Transformer│
│  Data        │ <────────────────────────── │  ├─ Two-Tower Retrieval│
└──────────────┘  {results: [{id,score,...}]}  │  ├─ FAISS ANN Index  │
                                               │  └─ MLP Scorer       │
┌──────────────┐                               └──────────────────────┘
│  Go (Video)  │  (not a direct caller —       Docker · GPU · <10ms
│  Metadata    │   Java assembles candidates)
└──────────────┘
```

## Quick Start

### Local (CPU)

```bash
pip install -e phoenix/
python phoenix/server.py --port 8080
```

Verify:

```bash
curl -X POST http://localhost:8080/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d @phoenix/edu/example_request.json
```

### Docker (GPU recommended)

```bash
docker compose up -d
```

OpenAPI docs at `http://localhost:8080/docs`.

---

## API Reference

### `POST /api/v1/recommend`

Recommend videos for a user. The service is **stateless** — all data is passed in the request body. No database connection, no side effects.

#### Request

```jsonc
{
  "user": {
    "user_id": "u_001",              // required: unique user identifier
    "grade": 9,                      // 7=初一 … 12=高三
    "preferred_subjects": [1, 2, 3], // subject IDs the user prefers
    "weak_kp_ids": [3, 4, 16],       // knowledge points where user is weak
    "strong_kp_ids": [1, 5, 24]      // knowledge points user has mastered
  },
  "history": [{
    "video_id": "v_012",             // video the user watched
    "subject_id": 1,                 // 1=数学 2=物理 … 9=政治
    "kp_ids": [3, 4],                // knowledge points covered in this video
    "watch_ratio": 0.85,             // fraction of video watched (0-1)
    "liked": true,                   // user liked this video?
    "collected": false,
    "shared": false,
    "replayed": false,
    "watch_duration_sec": 1530,      // seconds spent watching
    "quiz_after_score": 0.72,        // quiz score on related KPs after watching (0-1)
    "timestamp": 1719300000          // optional unix timestamp
  }],
  "candidates": [{
    "video_id": "v_012",             // candidate to score
    "title": "二次函数精讲",           // for explainability (optional)
    "subject_id": 1,
    "grade_min": 8,                  // suitable grade range
    "grade_max": 12,
    "kp_ids": [3, 4],                // knowledge points taught
    "difficulty": 3,                 // 1=easy … 5=hard
    "duration_sec": 1800,
    "teacher_id": "t_01",
    "tag_ids": [1, 2, 3]             // 1=概念讲解 2=例题精讲 …
  }],
  "top_k": 20                        // how many results to return (1-200)
}
```

#### Response

```jsonc
{
  "results": [
    {
      "video_id": "v_012",
      "score": 2.7911,                     // final weighted score
      "retrieval_score": 0.2720,           // two-tower similarity
      "probs": {
        "watch_complete": 0.806,           // P(user will watch to completion)
        "quiz_improvement": 0.676,         // P(quiz scores will improve)
        "like": 0.297,
        "collect": 0.770,
        "share": 0.721,
        "replay": 0.642,
        "follow_teacher": 0.402,
        "comment": 0.588,
        "skip": 0.353,                     // P(user will skip quickly)
        "not_interested": 0.352            // P(user will mark "not interested")
      },
      "reasons": [
        {"type": "weak", "label": "补弱", "kps": ["二次函数"]},
        {"type": "pref", "label": "偏好科目"}
      ]
    }
  ],
  "meta": {
    "elapsed_ms": 4.2,
    "candidates_in": 500,
    "retrieved": 200,
    "returned": 20,
    "version": "1.0.0"
  }
}
```

### `GET /health`

```json
{"status": "ok", "version": "1.0.0"}
```

### `GET /docs`

Interactive OpenAPI (Swagger) documentation.

---

## How It Works

### Two-stage pipeline

```
STAGE 1 — Retrieval (Two-Tower)
  User Tower:  user profile + watch history → Grok-1 Transformer → L2-normalized vector
  Video Tower: video metadata → 2-layer MLP (SiLU) → L2-normalized vector
  Similarity:  dot product → FAISS ANN Index → Top-200 candidates

STAGE 2 — Ranking (Transformer)
  [User | History₁…History₁₂₈ | Candidate₁…Candidate₃₂] → Grok-1 Transformer
  → per-action logits → sigmoid → 10 engagement probabilities
  → weighted sum → final score

Score = 1.0·P(watch) + 1.2·P(quiz_improve) + 0.7·P(collect) + 0.5·P(like)
        + 0.6·P(replay) + 0.4·P(follow) + 0.3·P(comment) + 0.3·P(share)
        − 0.5·P(skip) − 0.8·P(not_interested)
```

### Why quiz_improvement has the highest weight (1.2)

In educational recommendation, the core signal is whether a student **actually learns** after watching a video. If quiz scores on related knowledge points improve after watching → the video is effective → it should be recommended more. This is the key difference from social media recommendation.

---

## Action Types

| # | Action | Weight | Meaning | Data Source |
|---|---|---|---|---|
| 0 | `watch_complete` | **+1.0** | Watched >80% of video | Video playback tracking |
| 1 | `like` | +0.5 | Liked the video | Video interaction events |
| 2 | `collect` | +0.7 | Bookmarked / saved | Video interaction events |
| 3 | `share` | +0.3 | Shared to classmates | Video interaction events |
| 4 | `replay` | +0.6 | Re-watched the video | Video playback tracking |
| 5 | `follow_teacher` | +0.4 | Followed the teacher | Video interaction events |
| 6 | `comment` | +0.3 | Left a comment/question | Video interaction events |
| 7 | `quiz_improvement` | **+1.2** ⭐ | Quiz scores improved after watching | Quiz record tracking |
| 8 | `skip` | **−0.5** | Skipped within 10 seconds | Video playback tracking |
| 9 | `not_interested` | **−0.8** | Marked "not interested" | Video interaction events |

---

## Integration Guide

### Java (Spring Boot)

```java
// Assemble request from PostgreSQL
var request = Map.of(
    "user", Map.of("user_id", userId, "grade", grade, ...),
    "history", historyList,  // query from your DB
    "candidates", videoList,  // query from video service
    "top_k", 20
);

// POST to recommendation service
var response = restTemplate.postForObject(
    "http://edu-recsys:8080/api/v1/recommend",
    request,
    RecommendResponse.class
);

// Sort by score, take top-N
response.getResults().stream()
    .sorted(Comparator.comparing(Result::getScore).reversed())
    .limit(10)
    .map(Result::getVideoId)
    .toList();
```

### Go

```go
type RecommendRequest struct {
    User       UserProfile      `json:"user"`
    History    []UserHistory    `json:"history"`
    Candidates []VideoCandidate `json:"candidates"`
    TopK       int              `json:"top_k"`
}

resp, _ := http.Post("http://edu-recsys:8080/api/v1/recommend",
    "application/json", body)
// parse resp into RecommendResponse, sort by Score descending
```

### Key design decisions for callers

1. **Send 200-1000 candidates** per request. FAISS ANN index is built from these candidates each call (< 1ms for 1000 vectors at dim=128).
2. **Send up to 128 history items**. The model truncates to 128 (Phoenix `history_seq_len`).
3. **Include quiz_after_score whenever available**. It's the highest-weighted action.
4. **The service is stateless**. No sessions, no caching, no database. Scale horizontally with a load balancer.

---

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `--host` | `0.0.0.0` | Bind address |
| `--port` | `8080` | HTTP port |
| `--reload` | `false` | Hot reload (dev only) |

Model parameters (in `edu/recommender.py`):

| Parameter | Default | Description |
|---|---|---|
| `emb_size` | 128 | Embedding dimension |
| `num_layers` | 4 | Transformer decoder layers |
| `num_heads` | 4 | Attention heads |
| `key_size` | 32 | Per-head key dimension |
| `history_len` | 128 | Max history sequence length |
| `candidate_len` | 32 | Max candidates per batch |
| `ann_threshold` | 10000 | Switch from FlatIP to HNSW |

---

## File Structure

```
x-algorithm/
├── Dockerfile
├── docker-compose.yml
├── LICENSE                        Apache 2.0
├── README.md                      This file
├── README.zh-CN.md                中文版
└── phoenix/
    ├── grok.py                    Grok-1 Transformer (RMSNorm, RoPE, GQA)
    ├── recsys_model.py            Ranking model — 10 educational actions
    ├── recsys_retrieval_model.py  Two-tower retrieval — expanded features
    ├── runners.py                 Inference runners + model loading
    ├── run_pipeline.py            CLI demo (development validation)
    ├── server.py                  uvicorn entry point
    ├── pyproject.toml             Dependencies
    └── edu/
        ├── __init__.py
        ├── actions.py             Action names + weights configuration
        ├── schema.py              Pydantic request/response models
        ├── index.py               FAISS ANN index (FlatIP / HNSW)
        ├── recommender.py         Orchestrator: retrieval → ranking → response
        └── service.py             FastAPI application + routes
```

## Performance

| Candidates | Retrieval | Ranking | Total |
|---|---|---|---|
| 100 | 0.1 ms | 2 ms | ~3 ms |
| 500 | 0.3 ms | 3 ms | ~5 ms |
| 1,000 | 0.5 ms | 4 ms | **~6 ms** |
| 10,000 | 2 ms (HNSW) | 8 ms | ~12 ms |

Measured on NVIDIA T4, embedding dim=128, batch size=1.

---

## Roadmap

- [x] v1.0 — Stateless recommendation API (current)
- [ ] v1.1 — Model training pipeline (export training data from caller's DB)
- [ ] v1.2 — Fine-tuned checkpoint loading
- [ ] v1.3 — A/B experiment framework (multi-armed bandit)
- [ ] v2.0 — Online learning (incremental weight updates)

---

## License

[Apache 2.0](LICENSE) — same as the original X.AI Phoenix project.

## Credits

- [X.AI Phoenix](https://github.com/xai-org/x-algorithm) — the open-source Twitter/X recommendation algorithm
- [Grok-1](https://github.com/xai-org/grok-1) — the transformer architecture used in Phoenix
