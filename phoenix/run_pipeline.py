#!/usr/bin/env python3
"""
CLI demo pipeline for educational video recommendation.

Usage:
    python run_pipeline.py                            # single demo (random data)
    python run_pipeline.py --json request.json         # from JSON file
    python run_pipeline.py --host http://localhost:8080 --user u_001  # call server API

For development validation without starting the server.
"""

import argparse
import json
import logging
import random
import sys
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-5s | %(message)s", datefmt="%H:%M:%S")
logging.getLogger("jax").setLevel(logging.WARNING)

log = logging.getLogger("pipeline")


def generate_demo_request(num_candidates=50) -> dict:
    """Generate a realistic demo request."""
    subjects = ["数学","物理","化学","生物","英语","语文","历史","地理","政治"]
    kps = [f"KP-{i:03d}" for i in range(1, 51)]
    tags = ["概念讲解","例题精讲","解题技巧","实验演示","考点突破","易错题集","真题解析","名师课堂","考前冲刺","同步课堂"]

    history = []
    for _ in range(random.randint(5, 20)):
        history.append({
            "video_id": f"v_{random.randint(1,9999):04d}",
            "subject_id": random.randint(1, 9),
            "kp_ids": random.sample(range(1, 51), random.randint(1, 4)),
            "watch_ratio": round(random.uniform(0.1, 1.0), 2),
            "liked": random.random() < 0.3,
            "collected": random.random() < 0.15,
            "shared": random.random() < 0.05,
            "replayed": random.random() < 0.1,
            "watch_duration_sec": random.randint(60, 3600),
            "quiz_after_score": round(random.uniform(0.2, 1.0), 2),
        })

    candidates = []
    for i in range(num_candidates):
        candidates.append({
            "video_id": f"v_{i:04d}",
            "title": f"视频-{i}: {random.choice(subjects)}知识点讲解",
            "subject_id": random.randint(1, 9),
            "grade_min": random.randint(7, 9),
            "grade_max": random.randint(9, 12),
            "kp_ids": random.sample(range(1, 51), random.randint(1, 4)),
            "difficulty": random.randint(1, 5),
            "duration_sec": random.randint(300, 3600),
            "teacher_id": f"t_{random.randint(1,20):03d}",
            "tag_ids": random.sample(range(1, len(tags)+1), random.randint(2, 5)),
        })

    return {
        "user": {
            "user_id": "demo_user_001",
            "grade": 9,
            "preferred_subjects": [1, 2, 3],
            "weak_kp_ids": random.sample(range(1, 51), 5),
            "strong_kp_ids": random.sample(range(1, 51), 3),
        },
        "history": history,
        "candidates": candidates,
        "top_k": 20,
    }


def main():
    parser = argparse.ArgumentParser(description="Education Video Recommendation CLI Demo")
    parser.add_argument("--json", help="Path to JSON request file")
    parser.add_argument("--host", help="API server host (e.g. http://localhost:8080)")
    parser.add_argument("--user", default="demo_user_001", help="User ID (for server mode)")
    parser.add_argument("--candidates", type=int, default=50, help="Number of random candidates to generate")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K results to return")
    args = parser.parse_args()

    if args.json:
        with open(args.json, encoding="utf-8") as f:
            req = json.load(f)
        log.info("Loaded request from %s", args.json)
    else:
        req = generate_demo_request(args.candidates)
        log.info("Generated demo request: %d history, %d candidates",
                 len(req["history"]), len(req["candidates"]))

    if args.host:
        # Server mode: HTTP call
        import urllib.request
        url = f"{args.host.rstrip('/')}/api/v1/recommend"
        data = json.dumps(req).encode("utf-8")
        r = urllib.request.urlopen(url, data=data, timeout=30)
        resp = json.loads(r.read())
    else:
        # Local mode: import and run directly
        sys.path.insert(0, ".")
        from edu.recommender import EduRecommender
        rec = EduRecommender(emb_size=128, num_layers=2, num_heads=4, history_len=64, candidate_len=32)
        resp = rec.recommend(user=req["user"], history=req["history"],
                             candidates=req["candidates"], top_k=args.top_k)

    # Print results
    print(f"\n{'='*90}")
    print(f"  User: {req['user']['user_id']} (G{req['user']['grade']})")
    print(f"  History: {len(req['history'])} | Candidates: {len(req['candidates'])}")
    print(f"  Pipeline: {resp['meta']['elapsed_ms']}ms | Results: {len(resp['results'])}")
    print(f"{'='*90}")
    print(f"  {'#':<3} {'Score':>7} {'Ret':>7} {'Video ID':<12} {'Title':<35} {'Reasons'}")

    for i, r in enumerate(resp["results"][:args.top_k]):
        reasons = ",".join(f"{rr['label']}" for rr in r.get("reasons", [])) or "-"
        title = r.get("title", r.get("video_id", ""))[:35]
        print(f"  {i+1:<3} {r['score']:>7.4f} {r.get('retrieval_score',0):>7.4f} "
              f"{r['video_id']:<12} {title:<35} [{reasons}]")

    if resp["results"]:
        r0 = resp["results"][0]
        if "probs" in r0:
            print(f"\n  Top-1 action probabilities:")
            for k, v in r0["probs"].items():
                bar = "#" * int(v * 20) + "-" * (20 - int(v * 20))
                print(f"    {k:<20} [{bar}] {v:.4f}")
    print(f"{'='*90}\n")


if __name__ == "__main__":
    main()
