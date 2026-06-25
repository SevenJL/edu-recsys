FROM nvidia/cuda:12.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3-pip && \
    rm -rf /var/lib/apt/lists/*

RUN python3.11 -m pip install --no-cache-dir \
    "jax[cuda12]" \
    dm-haiku \
    numpy \
    fastapi \
    "uvicorn[standard]" \
    pydantic \
    faiss-gpu

WORKDIR /app
COPY phoenix/ /app/

EXPOSE 8080

CMD ["python3.11", "server.py", "--host", "0.0.0.0", "--port", "8080"]
