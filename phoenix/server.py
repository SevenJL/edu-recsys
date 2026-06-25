#!/usr/bin/env python3
"""
Educational Video Recommendation Server

Usage:
    python server.py [--port 8080] [--host 0.0.0.0]

Endpoints:
    POST /api/v1/recommend  — recommend videos
    GET  /health            — health check
    GET  /docs              — OpenAPI docs
"""

import argparse
import logging
import sys

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Educational Video Recommendation Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("jax").setLevel(logging.WARNING)
    logging.getLogger("absl").setLevel(logging.WARNING)

    log = logging.getLogger("server")
    log.info("Starting Educational Video Recommendation Server v1.0.0")
    log.info("  API:  http://%s:%d/api/v1/recommend", args.host, args.port)
    log.info("  Docs: http://%s:%d/docs", args.host, args.port)
    log.info("  --------------------------------------------------")

    uvicorn.run(
        "edu.service:create_app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        factory=True,
        log_level="info",
    )


if __name__ == "__main__":
    main()
