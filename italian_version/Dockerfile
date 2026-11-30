FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

ENV HF_HOME=/app/.cache/huggingface \
    HF_HUB_CACHE=/app/.cache/huggingface/hub \
    TRANSFORMERS_CACHE=/app/.cache/huggingface/hub \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/huggingface/hub \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git build-essential curl \
        && rm -rf /var/lib/apt/lists/* \
        && ln -s /usr/bin/python3 /usr/bin/python

COPY requirements.txt /app/requirements.txt
COPY gliner_model/GLiNER /app/libs/GLiNER

RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r /app/requirements.txt \
    && python -m pip install --no-cache-dir fastapi requests "granian[reload]" "uvicorn[standard]"

RUN pip install torch --index-url https://download.pytorch.org/whl/cu121

COPY src /app/src
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh && mkdir -p /app/index_cache

# Pre-download the models into the image so runtime is fully offline.
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
from gliner import GLiNER; \
SentenceTransformer('intfloat/multilingual-e5-large'); \
CrossEncoder('vincolle/reranker-bert-italian-uncased-mmarco-mnrl'); \
GLiNER.from_pretrained('urchade/gliner_multi-v2.1')"

EXPOSE 8000

CMD ["granian", \
     "--interface", "asgi", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "server:app"]

ENTRYPOINT ["/app/docker-entrypoint.sh"]