#!/bin/sh
set -e

echo "**** University Career Counselor App ****"
echo "HF_HOME            = ${HF_HOME}"
echo "HF_HUB_CACHE       = ${HF_HUB_CACHE}"

python - <<'PY'
import sys
from huggingface_hub import try_to_load_from_cache
import config

models = [config.EMBEDDING_MODEL, config.RERANK_MODEL]
missing = [m for m in models if not isinstance(try_to_load_from_cache(m, "config.json"), str)]
if missing:
    print(f"[entrypoint] FATAL: missing from cache: {missing}", file=sys.stderr)
    sys.exit(1)
print("[entrypoint] All models found in cache.")
PY

echo ""
echo "Building/loading RAG cache..."
python -u /app/src/build_index.py

echo ""
echo "**** Starting application ****"
exec "$@"