
# ELOQUENCE

## University Career Counselor (CNR Pilot) — HTTP API

An Italian chat based career-counseling service that helps Italian students choose a university degree programme based on their profile and personality.

The service collects a **student profile** (field of interest, region of living and willingness to relocate, career goals, academic background), administers an **8-question RIASEC interest assessment**, and retrieves **grounded university programme recommendations** from an Italian course catalogue using FAISS + reranking (Embedding model: "sentence-transformers/all-MiniLM-L6-v2", Reranking model: "cross-encoder/ms-marco-MiniLM-L-6-v2"). After recommendations are delivered, the counselor answers **follow-up questions** about capability, prerequisites, or suitability of the recommended university programme using only the retrieved evidence.

The application is exposed as a **REST API** (FastAPI + Granian) with a matching CLI client. Everything runs fully containerised via `docker compose`.

---

## 1. Architecture

```text
┌────────────────────┐   HTTP/JSON   ┌──────────────────────────────────────────────┐
│ client.py (CLI)    │ ────────────► │ server.py (FastAPI + Granian)                │
│ curl / Postman     │ ◄──────────── │                                              │
└────────────────────┘               │  ├── SessionManager                          │
                                     │  │    └── CounselorSession                   │
                                     │  │         ├── ProfileCollectionOrchestrator │
                                     │  │         ├── OOD / Length / Finish guards  │
                                     │  │         └── sdialog.Agent                 │
                                     │  └── api_schemas (Pydantic)                  │
                                     └──────────────────────────────────────────────┘
                                                │
                                                ▼
                                     ┌─────────────────────────────┐
                                     │ RAG + RIASEC + LLM          │
                                     │ (shared process singletons) │
                                     └─────────────┬───────────────┘
                                                   │ HTTP
                                                   ▼
                                     ┌──────────────────────────────────┐
                                     │ Ollama container (Gemma4:26b)    │
                                     └──────────────────────────────────┘
```

| File | Responsibility |
|---|---|
| `src/server.py` | FastAPI application, all endpoints, session views, startup hook |
| `src/session_manager.py` | In-memory session registry (TTL 1 h, max 200 sessions) |
| `src/api_schemas.py` | Pydantic request/response models |
| `src/university_counselor.py` | `CounselorSession`, `ProfileCollectionOrchestrator`, OutOfDomainGuard, LengthGuard, `make_postprocess_fn` |
| `src/extraction.py` | GLiNER + Gemma4 entity extraction, RIASEC scoring, valence interpretation |
| `src/normalization.py` | Canonicalisation of user utterance to schema values |
| `src/rag/retrieval.py` | FAISS retrieval, geographic + level filters, reranker |
| `src/rag/recommendations.py` | LLM programme selection and per-programme explanations |
| `src/client.py` | CLI client |
| `src/config.py` | Model identifiers, cache paths, region policies |
| `src/build_index.py` | Builds or loads the FAISS index cache |

**Session model:** each `POST /v1/chat/cnr_dm_ita` request is stateful.
A session is created lazily on the first request for a given
`session_id` (or on the first `GET /sessions/{id}/welcome`). 
 Sessions expire after 1 hour of inactivity and are capped at 200 concurrent
sessions; both are configurable in `src/server.py` via `SessionManager(ttl_seconds=…, max_sessions=…)`.

---

## 2. Prerequisites

### 2.1 Required software

| Tool | Minimum | Verify |
|---|---|---|
| Docker Engine | 24.0 | `docker --version` |
| Docker Compose | 2.20 | `docker compose version` |
| NVIDIA driver + Container Toolkit | driver ≥ 535 | `nvidia-smi` |
| Git | any | `git --version` |


### 2.2 GPU

The retrieval layer initialises `SentenceTransformer` and `CrossEncoder` on CUDA by default; without a GPU the application runs
on CPU (much slower per turn). Verify GPU access from a container:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

If this prints the GPU list, you are ready. If it errors, either install the NVIDIA Container Toolkit or edit `docker-compose.yaml` to remove the `deploy.resources.reservations.devices` blocks (and set `config.DEVICE = "cpu"`).


## 3. Configuration

Two files matter:

### 3.1 `src/config.py`

| Key | Purpose |
|---|---|
| `MODEL_URI` | Ollama model tag (e.g. `gemma4:26b`) |
| `OLLAMA_BASE_URL` | Ollama endpoint (default `http://ollama:11434` when inside compose) |
| `EMBEDDING_MODEL` | SentenceTransformer ("sentence-transformers/all-MiniLM-L6-v2") used for FAISS |
| `RERANK_MODEL` | CrossEncoder ("cross-encoder/ms-marco-MiniLM-L-6-v2") used for reranking |
| `DEVICE` | `"cuda"` if a GPU is available, else `"cpu"` |
| `TOP_K` / `FINAL_K` | Retrieval pool sizes (number of chunks before and after reranking) |
| `VALID_REGIONS` / `NEARBY_REGIONS` | Geographic policy for mobility preferences |
| `INDEX_CACHE_DIR` | Where the FAISS index is cached |

### 3.2 `Dockerfile`

The `RUN python -c "…"` step at the bottom of the Dockerfile
**pre-downloads the models into the image**. It must reference
**exactly the same strings** as `config.EMBEDDING_MODEL` and
`config.RERANK_MODEL`. 

---

## 4. Build, run, test — step by step

### 4.1 Build the image

```bash
docker compose build
```

For a clean rebuild that discards every cached layer:

```bash
docker compose build --no-cache
```

### 4.2 Start Ollama and pull the LLM

```bash
docker compose up -d ollama
```

Wait a few seconds, then verify:

```bash
docker compose ps ollama
docker compose logs --tail=20 ollama
```

Pull the LLM (replace with your `MODEL_URI`):

```bash
docker compose exec ollama ollama pull gemma4:26b
```

Confirm the LLM is pulled:

```bash
docker compose exec ollama ollama list
```

The first column of `ollama list` **must** match `config.MODEL_URI` exactly.

### 4.3 Start the API server

```bash
docker compose up university-counselor-app-italian
```

The entrypoint performs the following, in order:

1. Cache sanity check (fails fast if a model is missing).
2. `python -u /app/src/build_index.py` — builds or loads the FAISS index.
3. `exec "$@"` — launches the Dockerfile `CMD`, which is
   `granian --interface asgi --host 0.0.0.0 --port 8000 --workers 1 server:app`.

You are ready when the log ends with:

```
**** Starting application ****
[INFO] Starting granian (main PID: 1)
[INFO] Listening at: http://0.0.0.0:8000
```

The **first** start builds the FAISS index. Subsequent starts load from `/app/index_cache/` in ~5 s.

### 4.4 Verify the port is published

```bash
docker compose port university-counselor-app-italian 8000
```


…then  
`docker compose up -d --force-recreate university-counselor-app-italian`.

### 4.5 Health check

```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```

Expected:

```json
{
  "status": "healthy",
  "session_count": 0
}
```

Only once this returns JSON should you proceed to the API calls
below.

---

## 5. API reference

All endpoints use JSON in and JSON out. Interactive OpenAPI docs are
available at **http://localhost:8000/docs**.

### 5.1 Endpoints summary

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat/cnr_dm_ita` | One turn of dialogue |
| `GET`  | `/sessions/{session_id}/welcome` | Fetch the counselor's welcome message (creates the session if needed) |
| `GET`  | `/state/{session_id}` | Current state and full history |
| `POST` | `/reset/{session_id}` | Reset a session in place |
| `POST` | `/end/{session_id}` | End a session, return summary, delete state |
| `GET`  | `/health` | Liveness + active session count |

### 5.2 `POST /v1/chat/cnr_dm_ita`

**Request** (`ChatRequest`):

| Field | Type | Constraint |
|---|---|---|
| `user_input` | `str` | 1–4000 chars |
| `session_id` | `str` | 1–128 chars, default `"default"` |

**Response** (`ChatResponse`):

| Field | Type | Notes |
|---|---|---|
| `response` | `str` | Counselor reply |
| `entities` | `Dict[str, List[str]]` | Every filled profile slot (plus `riasec_profile` / `riasec_description` once available) |
| `turn_count` | `int` | Number of user turns so far |
| `terminated` | `bool` | `true` once recommendations are delivered or the session has ended |


**Example**

```bash
curl -s -X POST http://localhost:8000/v1/chat/cnr_dm_ita \
     -H "Content-Type: application/json" \
     -d '{"user_input":"My name is Helen and I just finished high school",
          "session_id":"helen"}' | python3 -m json.tool
```

```json
{
  "response": "Nice to meet you, Helen. Which subject or field of study interests you?",
  "entities": {
    "name": ["Helen"],
    "academic_background": ["high school"]
  },
  "category": null,
  "turn_count": 1,
  "terminated": false,
}
```


### 5.3 `GET /state/{session_id}`

Returns the current dialogue state, the full turn history, and the
projected entities. Returns **404** if the session does not exist.

**Response** (`SessionStateResponse`):

```json
{
  "session_id": "helen",
  "state": {
    "entities": {"name": ["Helen"], "region": ["south"], "...": []},
    "category": "computer engineering",
    "turn_count": 4,
    "terminated": false,
    "ood": false
  },
  "history": [
    {"speaker": "system", "text": "Hello! I help students …"},
    {"speaker": "user",   "text": "Hi, my name is Helen …"},
    {"speaker": "system", "text": "Nice to meet you, Helen …"}
  ],
  "entities": {"name": ["Helen"], "region": ["south"]},
  "category": "computer engineering",
  "turn_count": 4,
  "terminated": false
}
```

**Example**

```bash
curl -s http://localhost:8000/state/helen | python3 -m json.tool
```

### 5.4 `POST /reset/{session_id}`

Resets the session **in place** — same `session_id`, fresh state, but
the underlying `CounselorSession` instance is preserved. Useful when
you want to restart a conversation without changing URLs.

**Response**:

```json
{"message": "Session helen reset successfully"}
```

**Example**

```bash
curl -s -X POST http://localhost:8000/reset/helen
```

### 5.5 `POST /end/{session_id}`

Returns a one-line summary and the full history, then **deletes** the
session. Returns **404** if the session does not exist.

**Response** (`SummaryResponse`):

```json
{
  "session_id": "helen",
  "summary": "Session helen ended after 12 user turns. Profile complete: True. RIASEC complete: True. Post-recommendation: True.",
  "entities": {"name": ["Helen"], "region": ["south"], "...": []},
  "history": [{"speaker": "system", "text": "..."}, {"speaker": "user", "text": "..."}]
}
```

**Example**

```bash
curl -s -X POST http://localhost:8000/end/helen | python3 -m json.tool
```

### 5.7 `GET /health`

**Response** (`HealthResponse`):

```json
{"status": "healthy", "session_count": 0}
```

---

## 6. Testing the API

### 6.1 Manual test

```bash
# Create the session + fetch welcome in one call
SID="marco-$(date +%s)"
curl -s "http://localhost:8000/sessions/$SID/welcome" | python3 -m json.tool

# Send messages
curl -s -X POST http://localhost:8000/v1/chat/cnr_dm_ita \
     -H "Content-Type: application/json" \
     -d "{\"user_input\":\"My name is Marco\",\"session_id\":\"$SID\"}" | python3 -m json.tool

# Inspect
curl -s "http://localhost:8000/state/$SID" | python3 -m json.tool

# Close
curl -s -X POST "http://localhost:8000/end/$SID" | python3 -m json.tool
```

### 6.2 CLI client

The client wraps all endpoints and is the fastest way to exercise the
full dialogue.

From the host:

```bash
python3 -m pip install requests        # once
python3 src/client.py --url http://localhost:8000 --session-id helen
```

Inside a one-shot container:

```bash
docker compose --profile client run --rm client
```

Options:

```
--url         Base URL of the API server (default: http://127.0.0.1:8000)
--session-id  Session identifier (default: test_session)
```

Exit commands: `exit`, `quit`, `q`, `ciao`, `arrivederci`, `addio`, `bye`.

The client performs three things at startup, in order:

1. `GET /health` — exits cleanly if the server is unreachable.
2. `GET /sessions/{session_id}/welcome` — prints the greeting.
3. Enters the chat loop, calling `POST /v1/chat/cnr_dm_ita` for each line.

On exit it calls `POST /end/{session_id}` to free the session.

---

## 7. Project layout

```text
.
├── Dockerfile
├── docker-compose.yaml
├── docker-entrypoint.sh
├── requirements.txt
├── README.md
├── gliner_model/
│   └── GLiNER/
├── src/
│   ├── server.py
│   ├── session_manager.py
│   ├── api_schemas.py
│   ├── client.py
│   ├── university_counselor.py
│   ├── config.py
│   ├── extraction.py
│   ├── normalization.py
│   ├── models.py
│   ├── llm.py
│   ├── build_index.py
│   ├── italian_universities/
│   │   └── *.txt
│   └── rag/
│       ├── __init__.py
│       ├── documents.py
│       ├── indexing.py
│       ├── retrieval.py
│       └── recommendations.py
├── index_cache/                (generated at runtime)

```


## 9. Command workflow

```bash
# 1. Start the stack
docker compose up -d ollama
docker compose up university-counselor-app-italian

# 2. Wait for the server to be ready
until curl -sf http://localhost:8000/health >/dev/null; do
    echo "waiting for server..."; sleep 5
done
echo "server ready"

# 3. Run the client
python3 src/client.py --url http://localhost:8000 --session-id helen

# 4. Stop everything
docker compose down
```

**First run** only:

```bash
docker compose build
docker compose exec ollama ollama pull gemma4:26b
```

**After changing any source file** (`src/*.py`): rebuild the image
(`docker compose build`) and recreate the container
(`docker compose up -d --force-recreate university-counselor-app-italian`),
unless you have a bind mount for live editing.

**After changing models or embeddings**: rebuild the FAISS index.

```bash
rm -f index_cache/*.pkl
docker compose up -d --force-recreate university-counselor-app-italian
```

---

## 10. Clean shutdown

```bash
# Stop the containers, keep the model + index caches
docker compose down
# Stop and delete the model + index caches (frees ~20 GB)
docker compose down -v
rm -f index_cache/*.pkl
```

## 11. Minimal command sequence

```bash
docker compose build
docker compose up -d ollama
docker compose exec ollama ollama list
docker compose exec ollama ollama pull gemma4:26b
docker compose up university-counselor-app-italian  - and to another terminal python3 -i ./src/client.py
```
---


## 12. Tools used

- **SDialog** — Dialogue agent framework
- **Ollama** — Local Backend LLM runtime
- **Hugging Face** — `sentence-transformers` and `transformers`
- **GLiNER** — Zero-shot named-entity recognition
- **FAISS** — Vector similarity search
- **Granian** — Rust-based ASGI server


######################################################################################
