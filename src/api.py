import asyncio
import gzip
import inspect
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field


class _FastEmbedImportBlocker:
    def find_spec(self, fullname, _path=None, _target=None):
        if fullname == "fastembed" or fullname.startswith("fastembed."):
            raise ModuleNotFoundError("Qdrant's optional FastEmbed adapter is deferred.")
        return None


_FASTEMBED_IMPORT_LOCK = threading.Lock()
_fastembed_blocker = _FastEmbedImportBlocker()
sys.meta_path.insert(0, _fastembed_blocker)
try:
    from qdrant_client import QdrantClient, models
finally:
    sys.meta_path.remove(_fastembed_blocker)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    raw = os.getenv(name)
    value = raw.strip() if raw and raw.strip() else default.strip()
    while len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1].strip()
    return value or default.strip()


IS_VERCEL = bool(_env("VERCEL"))

if IS_VERCEL:
    for _cache_name, _cache_default in (
        ("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache"),
        ("HF_HOME", "/tmp/huggingface"),
        ("XDG_CACHE_HOME", "/tmp/.cache"),
    ):
        os.environ[_cache_name] = _env(_cache_name, _cache_default)

    _home = _env("HOME")
    if not _home or not os.access(_home, os.W_OK):
        os.environ["HOME"] = "/tmp"

    for _cache_name in ("FASTEMBED_CACHE_PATH", "HF_HOME", "XDG_CACHE_HOME"):
        try:
            Path(os.environ[_cache_name]).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"Warning: {_cache_name} cache setup failed ({type(exc).__name__}).", flush=True)

DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
QDRANT_STORAGE_DIR = BASE_DIR / "qdrant_storage"
SEED_PATH = BASE_DIR / "outputs" / "qdrant_seed.json.gz"
KG_FALLBACK_PATH = BASE_DIR / "outputs" / "knowledge_graph.json"

COLLECTION_NAME = "contracts_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

_QDRANT_CLIENT: QdrantClient | None = None
_QDRANT_MODE: str | None = None
_QDRANT_LOCK = threading.Lock()
_NEO4J_DRIVER = None
_NEO4J_LOCK = threading.Lock()
_NEO4J_HEALTH_LOCK = threading.Lock()
_NEO4J_HEALTH_CACHE: tuple[float, bool, str | None] | None = None
_NEO4J_HEALTH_CACHE_SECONDS = 30.0
_EMBEDDERS: tuple[object, object] | None = None
_EMBEDDERS_LOCK = threading.Lock()
_RERANKER = None
_RERANKER_LOCK = threading.Lock()
_RERANKER_FAILURE_AT: float | None = None
_RERANKER_RETRY_SECONDS = 60.0
_GEMINI_CLIENT = None
_GEMINI_LOCK = threading.Lock()
_ERRORS: dict[str, str] = {}
_ERRORS_LOCK = threading.Lock()
_REQUEST_LOCK = threading.Lock()
_MUTATION_LOCK = threading.Lock()


def _new_qdrant_client(*args, **kwargs) -> QdrantClient:
    with _FASTEMBED_IMPORT_LOCK:
        sys.meta_path.insert(0, _fastembed_blocker)
        try:
            return QdrantClient(*args, **kwargs)
        finally:
            sys.meta_path.remove(_fastembed_blocker)


def _exception_type(exc: Exception) -> str:
    return re.sub(r"[^A-Za-z0-9_.]", "", type(exc).__name__)[:80] or "Exception"


def _record_error(component: str, exc: Exception) -> None:
    key = f"{component}_error"
    message = f"{component.capitalize()} unavailable ({_exception_type(exc)})."
    with _ERRORS_LOCK:
        _ERRORS[key] = message


def _safe_exception_message(exc: Exception) -> str:
    message = " ".join(str(exc).split())
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD",
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "HF_TOKEN",
        "HF_ACCESS_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
    ):
        secret = _env(name)
        if len(secret) >= 2:
            message = message.replace(secret, "[redacted]")
    message = re.sub(
        r"(?i)([a-z][a-z0-9+.-]*://)[^\s/@]+:[^\s/@]+@",
        r"\1[redacted]@",
        message,
    )
    message = re.sub(
        r"(?i)([?&](?:token|api[_-]?key|password|secret|signature)=)[^&\s]+",
        r"\1[redacted]",
        message,
    )
    message = re.sub(
        r"(?i)\b(authorization|token|api[_ -]?key|password|secret)\b\s*[:=]\s*[^\s,;]+",
        r"\1=[redacted]",
        message,
    )
    return message[:160] or "No additional error details."


def _record_reranker_error(exc: Exception) -> None:
    error = f"{_exception_type(exc)}: {_safe_exception_message(exc)}"
    with _ERRORS_LOCK:
        _ERRORS["reranker"] = error
    print(f"Reranker unavailable ({error}).", flush=True)


def _clear_error(component: str) -> None:
    with _ERRORS_LOCK:
        _ERRORS.pop(f"{component}_error", None)


def _neo4j_query(query: str):
    from neo4j import Query

    return Query(query, timeout=5.0)


def _errors_snapshot() -> dict[str, str]:
    with _ERRORS_LOCK:
        return dict(_ERRORS)


def _ensure_vercel_fastembed_caches() -> None:
    cache_dir = Path("/tmp/fastembed_cache")
    hf_home = Path("/tmp/huggingface")
    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["FASTEMBED_CACHE_PATH"] = str(cache_dir)
    os.environ["HF_HOME"] = str(hf_home)


def _fastembed_loader_kwargs(loader) -> dict[str, str]:
    if not IS_VERCEL:
        return {}
    _ensure_vercel_fastembed_caches()
    parameters = inspect.signature(loader).parameters
    kwargs: dict[str, str] = {}
    if "cache_dir" in parameters:
        kwargs["cache_dir"] = "/tmp/fastembed_cache"

    token = _env("HF_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        for name in ("token", "hf_token", "hf_hub_token"):
            if name in parameters:
                kwargs[name] = token
                break
    return kwargs


def _safe_traceback(exc: Exception) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    return "".join(
        f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}\n'
        for frame in frames
    )


def _get_qdrant_mode() -> str:
    if _env("QDRANT_URL"):
        return "remote"
    if _is_memory_mode():
        return "memory"
    return "disk"


def _is_memory_mode() -> bool:
    if _env("QDRANT_URL"):
        return False
    mode = _env("QDRANT_MODE").lower()
    if mode == "memory" or IS_VERCEL:
        return True
    return not QDRANT_STORAGE_DIR.exists()


def _is_upload_enabled() -> bool:
    raw = _env("ENABLE_LIVE_UPLOAD").lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return not (IS_VERCEL or _is_memory_mode())


def _load_memory_qdrant(client: QdrantClient) -> int:
    if not SEED_PATH.is_file():
        raise FileNotFoundError("Qdrant seed file is missing.")
    with gzip.open(SEED_PATH, "rt", encoding="utf-8") as fh:
        seed = json.load(fh)

    schema = seed["schema"]
    dense_cfg = schema["dense"]
    sparse_cfg = schema["sparse"]
    dense_name = dense_cfg["name"]
    sparse_name = sparse_cfg["name"]
    dense_size = int(dense_cfg["size"])
    if dense_size <= 0:
        raise ValueError("Invalid dense vector size in Qdrant seed.")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            dense_name: models.VectorParams(
                size=dense_size,
                distance=models.Distance(dense_cfg["distance"]),
            )
        },
        sparse_vectors_config={
            sparse_name: models.SparseVectorParams(
                modifier=(
                    models.Modifier(sparse_cfg["modifier"])
                    if sparse_cfg.get("modifier") is not None
                    else None
                )
            )
        },
    )

    points = seed.get("points", [])
    batch_size = 64
    for start in range(0, len(points), batch_size):
        batch = points[start : start + batch_size]
        structs = []
        for point in batch:
            dense_vector = point["vector"][dense_name]
            sparse_vector = point["vector"][sparse_name]
            if len(dense_vector) != dense_size or len(sparse_vector["indices"]) != len(
                sparse_vector["values"]
            ):
                raise ValueError("Qdrant seed vectors do not match the collection schema.")
            structs.append(
                models.PointStruct(
                    id=point["id"],
                    vector={
                        dense_name: dense_vector,
                        sparse_name: models.SparseVector(
                            indices=sparse_vector["indices"],
                            values=sparse_vector["values"],
                        ),
                    },
                    payload=point["payload"],
                )
            )
        client.upsert(collection_name=COLLECTION_NAME, points=structs)
    return len(points)


def _get_qdrant_client() -> QdrantClient:
    global _QDRANT_CLIENT, _QDRANT_MODE
    with _QDRANT_LOCK:
        if _QDRANT_CLIENT is not None:
            return _QDRANT_CLIENT
        mode = _get_qdrant_mode()
        client = None
        try:
            if mode == "remote":
                client = _new_qdrant_client(
                    url=_env("QDRANT_URL"),
                    api_key=_env("QDRANT_API_KEY") or None,
                )
            elif mode == "memory":
                client = _new_qdrant_client(":memory:")
                loaded = _load_memory_qdrant(client)
                print(
                    f"Loaded {loaded} starter chunks into in-memory Qdrant.",
                    flush=True,
                )
            else:
                client = _new_qdrant_client(path=str(QDRANT_STORAGE_DIR))
            _QDRANT_CLIENT = client
            _QDRANT_MODE = mode
            _clear_error("qdrant")
            return client
        except Exception as exc:
            _record_error("qdrant", exc)
            if client is not None:
                try:
                    client.close()
                except Exception as close_exc:
                    print(
                        f"Warning: failed Qdrant cleanup ({_exception_type(close_exc)}).",
                        flush=True,
                    )
            raise RuntimeError("Qdrant is unavailable.") from None


def _get_neo4j_driver():
    global _NEO4J_DRIVER
    if not _neo4j_configured():
        return None
    with _NEO4J_LOCK:
        if _NEO4J_DRIVER is not None:
            return _NEO4J_DRIVER
        try:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                _env("NEO4J_URI"),
                auth=(_env("NEO4J_USERNAME"), _env("NEO4J_PASSWORD")),
                connection_timeout=5.0,
                connection_acquisition_timeout=5.0,
                max_transaction_retry_time=5.0,
                max_connection_lifetime=300,
            )
            _NEO4J_DRIVER = driver
            _clear_error("neo4j")
            return driver
        except Exception as exc:
            _record_error("neo4j", exc)
            return None


def _neo4j_health_status() -> tuple[bool, str | None]:
    global _NEO4J_HEALTH_CACHE
    with _NEO4J_HEALTH_LOCK:
        now = time.monotonic()
        if (
            _NEO4J_HEALTH_CACHE is not None
            and now - _NEO4J_HEALTH_CACHE[0] < _NEO4J_HEALTH_CACHE_SECONDS
        ):
            return _NEO4J_HEALTH_CACHE[1], _NEO4J_HEALTH_CACHE[2]

        connected = False
        error = None
        driver = _get_neo4j_driver()
        if driver is not None:
            try:
                driver.verify_connectivity()
                connected = True
                _clear_error("neo4j")
            except Exception as exc:
                _record_error("neo4j", exc)
                error = _errors_snapshot().get("neo4j_error")
        else:
            error = _errors_snapshot().get("neo4j_error")

        _NEO4J_HEALTH_CACHE = (time.monotonic(), connected, error)
        return connected, error


def _get_embedders():
    global _EMBEDDERS
    with _EMBEDDERS_LOCK:
        if _EMBEDDERS is not None:
            return _EMBEDDERS
        try:
            if IS_VERCEL:
                _ensure_vercel_fastembed_caches()
            with _FASTEMBED_IMPORT_LOCK:
                from fastembed import SparseTextEmbedding, TextEmbedding

            _EMBEDDERS = (
                TextEmbedding(
                    model_name=DENSE_MODEL,
                    **_fastembed_loader_kwargs(TextEmbedding),
                ),
                SparseTextEmbedding(
                    model_name=SPARSE_MODEL,
                    **_fastembed_loader_kwargs(SparseTextEmbedding),
                ),
            )
            _clear_error("embedder")
            return _EMBEDDERS
        except Exception as exc:
            _record_error("embedder", exc)
            raise HTTPException(
                status_code=503,
                detail="Embedding models are unavailable. Please try again later.",
            ) from None


def _get_reranker():
    global _RERANKER, _RERANKER_FAILURE_AT
    with _RERANKER_LOCK:
        if _RERANKER is not None:
            return _RERANKER
        if (
            _RERANKER_FAILURE_AT is not None
            and time.monotonic() - _RERANKER_FAILURE_AT < _RERANKER_RETRY_SECONDS
        ):
            return None
        try:
            if IS_VERCEL:
                _ensure_vercel_fastembed_caches()
            with _FASTEMBED_IMPORT_LOCK:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

            _RERANKER = TextCrossEncoder(
                model_name=RERANK_MODEL,
                **_fastembed_loader_kwargs(TextCrossEncoder),
            )
            _RERANKER_FAILURE_AT = None
            with _ERRORS_LOCK:
                _ERRORS.pop("reranker", None)
            _clear_error("embedder")
            return _RERANKER
        except Exception as exc:
            _RERANKER_FAILURE_AT = time.monotonic()
            _record_reranker_error(exc)
            return None


def _gemini_key() -> str:
    key = _env("GEMINI_API_KEY")
    return "" if (not key or key == "PASTE_YOUR_KEY_HERE") else key


def _get_gemini_client():
    global _GEMINI_CLIENT
    if not _gemini_key():
        _record_error("gemini", RuntimeError("GEMINI_API_KEY is not configured."))
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")
    with _GEMINI_LOCK:
        if _GEMINI_CLIENT is not None:
            return _GEMINI_CLIENT
        try:
            from google import genai

            _GEMINI_CLIENT = genai.Client(api_key=_gemini_key())
            _clear_error("gemini")
            return _GEMINI_CLIENT
        except HTTPException:
            raise
        except Exception as exc:
            _record_error("gemini", exc)
            raise HTTPException(
                status_code=503,
                detail="Gemini is unavailable. Please try again later.",
            ) from None

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
UPLOAD_BATCH_SIZE = 64
MAX_GRAPH_CHUNKS = 12
ALLOWED_LABELS = {
    "Contract",
    "Party",
    "Clause",
    "LegalConcept",
    "Requirement",
    "GoverningLaw",
}
GRAPH_KEYWORDS = (
    "terminat",
    "renew",
    "notice",
    "breach",
    "section ",
    "paragraph ",
    "govern",
    "liabilit",
    "indemnif",
    "obligation",
    "remed",
    "fee",
    "payment",
    "confidential",
    "assign",
    "expire",
    "initial term",
)

STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "when",
    "where", "which", "who", "how", "why", "can", "could", "would", "should",
    "are", "was", "were", "have", "has", "had", "does", "did", "not", "but",
    "into", "onto", "about", "under", "between", "these", "those", "their",
    "there", "they", "them", "than", "then", "also", "only", "other", "been",
    "any", "all", "related", "linked", "agreement", "agreements", "contract",
    "contracts", "clause", "clauses", "section", "sections", "tell", "explain",
    "list", "give", "show",
}


class AskRequest(BaseModel):
    question: str = Field(...)
    top_k: int = Field(default=6, ge=1, le=8)
    doc_name: str | None = None
    use_graph: bool = True


class SourceChunk(BaseModel):
    rank: int
    rrf_rank: int
    rerank_score: float
    doc_name: str
    page_number: int
    text: str


class GraphFact(BaseModel):
    source_id: str
    source_name: str
    source_label: str
    relation: str
    target_id: str
    target_name: str
    target_label: str
    evidence: str
    doc_name: str
    page_number: int


class GraphNodeDTO(BaseModel):
    id: str
    name: str
    label: str
    doc_name: str
    page_number: int


class GraphEdgeDTO(BaseModel):
    source: str
    target: str
    relation: str
    evidence: str
    doc_name: str
    page_number: int


class SubgraphPayload(BaseModel):
    nodes: list[GraphNodeDTO]
    edges: list[GraphEdgeDTO]


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    used_graph: bool
    doc_filter: str | None
    reranked: bool
    keywords: list[str]
    latency_ms: int
    sources: list[SourceChunk]
    graph_facts: list[GraphFact]
    subgraph: SubgraphPayload


def extract_keywords(question: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z]{3,}", question.lower())
    keywords: list[str] = []
    for tok in tokens:
        if tok in STOP_WORDS:
            continue
        stem = tok
        if len(stem) > 5 and stem.endswith("ies"):
            stem = stem[:-3] + "y"
        else:
            for suffix in ("ation", "ition", "ment", "ness", "ing", "ed", "es", "s"):
                if stem.endswith(suffix) and len(stem) - len(suffix) >= 5:
                    stem = stem[: -len(suffix)]
                    break
        if stem not in STOP_WORDS and stem not in keywords:
            keywords.append(stem)
    return keywords[:8]


def _neo4j_configured() -> bool:
    uri = _env("NEO4J_URI")
    username = _env("NEO4J_USERNAME")
    password = _env("NEO4J_PASSWORD")
    return bool(
        uri and username and password and "PASTE_" not in uri and "PASTE_" not in password
    )


def _load_local_graph_fallback(doc_name: str | None, limit: int) -> dict:
    if not KG_FALLBACK_PATH.is_file():
        return {"source": "unavailable", "nodes": [], "edges": []}

    try:
        raw = json.loads(KG_FALLBACK_PATH.read_text(encoding="utf-8"))
        nodes = raw.get("nodes", [])
        edges = raw.get("edges", [])

        if doc_name:
            edges = [e for e in edges if e.get("doc_name") == doc_name]
            keep_ids = {e["source"] for e in edges} | {e["target"] for e in edges}
            nodes = [n for n in nodes if n.get("doc_name") == doc_name or n["id"] in keep_ids]

        edges = edges[:limit]
        return {
            "source": "local_json",
            "nodes": [
                {
                    "id": n["id"],
                    "name": n["name"],
                    "label": n.get("label", "Entity"),
                    "doc_name": n.get("doc_name", "unknown"),
                    "page_number": int(n.get("page_number", 0)),
                }
                for n in nodes
            ],
            "edges": [
                {
                    "source": e["source"],
                    "target": e["target"],
                    "relation": e["relation"],
                    "evidence": e.get("evidence", ""),
                    "doc_name": e.get("doc_name", "unknown"),
                    "page_number": int(e.get("page_number", 0)),
                }
                for e in edges
            ],
        }
    except Exception as exc:
        _record_error("graph", exc)
        return {"source": "unavailable", "nodes": [], "edges": []}


def _build_subgraph(facts: list[dict]) -> dict:
    nodes_by_id: dict[str, dict] = {}
    edges: list[dict] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for f in facts:
        sid = f["source_id"]
        tid = f["target_id"]
        if sid and sid not in nodes_by_id:
            nodes_by_id[sid] = {
                "id": sid,
                "name": f["source_name"],
                "label": f["source_label"],
                "doc_name": f["source_doc"],
                "page_number": int(f["source_page"]),
            }
        if tid and tid not in nodes_by_id:
            nodes_by_id[tid] = {
                "id": tid,
                "name": f["target_name"],
                "label": f["target_label"],
                "doc_name": f["target_doc"],
                "page_number": int(f["target_page"]),
            }
        key = (sid, f["relation"], tid)
        if sid and tid and key not in seen_edges:
            seen_edges.add(key)
            edges.append(
                {
                    "source": sid,
                    "target": tid,
                    "relation": f["relation"],
                    "evidence": f["evidence"],
                    "doc_name": f["doc_name"],
                    "page_number": int(f["page_number"]),
                }
            )
    return {"nodes": list(nodes_by_id.values()), "edges": edges}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        if not IS_VERCEL:
            try:
                import truststore

                truststore.inject_into_ssl()
            except Exception as exc:
                print(
                    f"Warning: truststore SSL injection skipped ({_exception_type(exc)}).",
                    flush=True,
                )
        yield
    finally:
        global _QDRANT_CLIENT, _QDRANT_MODE, _NEO4J_DRIVER, _NEO4J_HEALTH_CACHE
        with _QDRANT_LOCK:
            if _QDRANT_CLIENT is not None:
                try:
                    _QDRANT_CLIENT.close()
                except Exception as exc:
                    print(
                        f"Warning: Qdrant shutdown failed ({_exception_type(exc)}).",
                        flush=True,
                    )
                finally:
                    _QDRANT_CLIENT = None
                    _QDRANT_MODE = None
        with _NEO4J_LOCK:
            if _NEO4J_DRIVER is not None:
                try:
                    _NEO4J_DRIVER.close()
                except Exception as exc:
                    print(
                        f"Warning: Neo4j shutdown failed ({_exception_type(exc)}).",
                        flush=True,
                    )
                finally:
                    _NEO4J_DRIVER = None
        with _NEO4J_HEALTH_LOCK:
            _NEO4J_HEALTH_CACHE = None


app = FastAPI(
    title="GraphRAG Legal Compliance API",
    version="0.5.0",
    lifespan=lifespan,
)
app.state.lock = _REQUEST_LOCK
app.state.model_name = _env("GEMINI_MODEL") or "gemini-3.5-flash-lite"
app.state.upload_enabled = _is_upload_enabled()


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request, exc: Exception):
    error_type = _exception_type(exc)
    print(
        f"Unhandled API exception ({error_type}).\n{_safe_traceback(exc)}",
        flush=True,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "error_type": error_type,
            "detail": "An unexpected server error occurred.",
        },
    )

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_extra_origins_raw = _env("ALLOWED_ORIGINS")
_cors_origins = (
    [o.strip() for o in _extra_origins_raw.split(",") if o.strip()]
    if _extra_origins_raw
    else _default_origins
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def retrieve_and_rerank(
    question: str,
    doc_filter: str | None = None,
    candidate_k: int = 15,
    top_k: int = 6,
) -> tuple[list[dict], bool]:
    dense_model, sparse_model = _get_embedders()
    qdrant = _get_qdrant_client()
    prefetch_filter = None
    if doc_filter:
        prefetch_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_name",
                    match=models.MatchValue(value=doc_filter),
                )
            ]
        )

    with _REQUEST_LOCK:
        dense_query = next(dense_model.query_embed(question)).tolist()
        sparse_raw = next(sparse_model.query_embed(question))
        sparse_query = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        response = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=candidate_k,
                    filter=prefetch_filter,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="bm25",
                    limit=candidate_k,
                    filter=prefetch_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=candidate_k,
            with_payload=True,
        )

        candidates = []
        for rrf_rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            candidates.append(
                {
                    "rrf_rank": rrf_rank,
                    "doc_name": payload.get("doc_name", "unknown"),
                    "page_number": int(payload.get("page_number", 0)),
                    "text": payload.get("text", ""),
                }
            )

        if not candidates:
            return [], False

    try:
        reranker = _get_reranker()
        if reranker is None:
            return _rrf_fallback(candidates, top_k), False
        scores = list(reranker.rerank(question, [c["text"] for c in candidates]))
        if len(scores) != len(candidates):
            raise RuntimeError("Cross-encoder returned an unexpected number of scores.")
    except Exception as exc:
        global _RERANKER, _RERANKER_FAILURE_AT
        with _RERANKER_LOCK:
            _RERANKER = None
            _RERANKER_FAILURE_AT = time.monotonic()
        _record_reranker_error(exc)
        return _rrf_fallback(candidates, top_k), False

    for cand, score in zip(candidates, scores):
        cand["rerank_score"] = float(score)

    # Rank-blended RRF between initial hybrid RRF rank and cross-encoder rank
    by_ce = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    for ce_rank, cand in enumerate(by_ce, start=1):
        cand["fused_score"] = (1.0 / (20 + cand["rrf_rank"])) + (1.0 / (20 + ce_rank))

    candidates.sort(key=lambda x: (x["fused_score"], x["rerank_score"]), reverse=True)
    top_chunks = candidates[:top_k]
    for rank, item in enumerate(top_chunks, start=1):
        item["rank"] = rank
    return top_chunks, True


def _rrf_fallback(candidates: list[dict], top_k: int) -> list[dict]:
    top_chunks = candidates[:top_k]
    for rank, item in enumerate(top_chunks, start=1):
        item["rank"] = rank
        item["rerank_score"] = 0.0
    return top_chunks


def fetch_graph_facts(
    question: str,
    chunks: list[dict],
    doc_filter: str | None = None,
    limit: int = 20,
) -> list[dict]:
    driver = _get_neo4j_driver()
    if driver is None:
        return []

    seen_pairs = set()
    doc_pages = []
    for ch in chunks:
        pair = (ch["doc_name"], ch["page_number"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            doc_pages.append({"doc_name": pair[0], "page_number": pair[1]})

    keywords = extract_keywords(question)

    cypher = """
    MATCH (seed:Entity)
    WHERE ($doc_filter IS NULL OR seed.doc_name = $doc_filter)
      AND (
        any(pair IN $doc_pages WHERE seed.doc_name = pair.doc_name AND seed.page_number = pair.page_number)
        OR any(kw IN $keywords WHERE toLower(seed.name) CONTAINS kw OR toLower(seed.id) CONTAINS kw)
      )
    WITH DISTINCT seed
    MATCH path = (seed)-[*1..2]-(:Entity)
    UNWIND relationships(path) AS rel
    WITH DISTINCT rel,
         CASE
           WHEN any(kw IN $keywords WHERE
             toLower(startNode(rel).name) CONTAINS kw
             OR toLower(endNode(rel).name) CONTAINS kw
             OR toLower(type(rel)) CONTAINS kw
             OR toLower(coalesce(rel.evidence, '')) CONTAINS kw) THEN 2
           WHEN any(pair IN $doc_pages WHERE
             rel.doc_name = pair.doc_name AND rel.page_number = pair.page_number) THEN 1
           ELSE 0
         END AS relevance
    ORDER BY relevance DESC, rel.doc_name, rel.page_number
    LIMIT $limit
    RETURN
      startNode(rel).id AS source_id,
      startNode(rel).name AS source_name,
      coalesce(startNode(rel).entity_type, 'Entity') AS source_label,
      coalesce(startNode(rel).doc_name, 'unknown') AS source_doc,
      coalesce(startNode(rel).page_number, 0) AS source_page,
      type(rel) AS relation,
      endNode(rel).id AS target_id,
      endNode(rel).name AS target_name,
      coalesce(endNode(rel).entity_type, 'Entity') AS target_label,
      coalesce(endNode(rel).doc_name, 'unknown') AS target_doc,
      coalesce(endNode(rel).page_number, 0) AS target_page,
      coalesce(rel.evidence, '') AS evidence,
      coalesce(rel.doc_name, 'unknown') AS doc_name,
      coalesce(rel.page_number, 0) AS page_number
    """

    try:
        with driver.session(database=_env("NEO4J_DATABASE") or None) as session:
            result = session.run(
                _neo4j_query(cypher),
                doc_filter=doc_filter,
                doc_pages=doc_pages,
                keywords=keywords,
                limit=limit,
            )
            facts = [dict(record) for record in result]
            _clear_error("neo4j")
            return facts
    except Exception as exc:
        _record_error("neo4j", exc)
        return []


@app.get("/api/health")
def health():
    qdrant_ok = False
    points_count = 0
    try:
        qdrant = _get_qdrant_client()
        with _REQUEST_LOCK:
            info = qdrant.get_collection(COLLECTION_NAME)
        points_count = info.points_count or 0
        qdrant_ok = True
        _clear_error("qdrant")
    except Exception as exc:
        _record_error("qdrant", exc)
    neo4j_ok, neo4j_error = _neo4j_health_status()
    errors = _errors_snapshot()
    if neo4j_error:
        errors["neo4j_error"] = neo4j_error

    return {
        "status": "ok" if qdrant_ok else "degraded",
        "collection": COLLECTION_NAME,
        "qdrant_chunks": points_count,
        "qdrant_mode": _QDRANT_MODE or _get_qdrant_mode(),
        "neo4j_connected": neo4j_ok,
        "gemini_configured": bool(_gemini_key()),
        "model": app.state.model_name,
        "upload_enabled": app.state.upload_enabled,
        "seed_exists": SEED_PATH.is_file(),
        "kg_fallback_exists": KG_FALLBACK_PATH.is_file(),
        "data_pdfs_count": sum(1 for _ in DATA_DIR.glob("*.pdf")),
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "errors": errors,
    }


@app.get("/api/keepalive")
def keepalive():
    global _NEO4J_HEALTH_CACHE
    qdrant_ok = False
    points_count = 0
    try:
        qdrant = _get_qdrant_client()
        with _REQUEST_LOCK:
            info = qdrant.get_collection(COLLECTION_NAME)
            points_count = info.points_count or 0
            qdrant_ok = True
        _clear_error("qdrant")
    except Exception as exc:
        _record_error("qdrant", exc)
        qdrant_ok = False

    neo4j_ok = False
    driver = _get_neo4j_driver()
    if driver is not None:
        try:
            with driver.session(database=_env("NEO4J_DATABASE") or None) as session:
                rec = session.run(_neo4j_query("RETURN 1 AS ok")).single()
                neo4j_ok = bool(rec and rec["ok"] == 1)
                if neo4j_ok:
                    _clear_error("neo4j")
        except Exception as exc:
            _record_error("neo4j", exc)
            neo4j_ok = False
    with _NEO4J_HEALTH_LOCK:
        _NEO4J_HEALTH_CACHE = None

    return {
        "ok": qdrant_ok,
        "qdrant_ok": qdrant_ok,
        "qdrant_chunks": points_count,
        "neo4j_ok": neo4j_ok,
    }


def split_into_sentences(text: str) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    parts = re.split(r"\n{2,}|(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text)
    return [" ".join(part.split()).strip() for part in parts if part.strip()]


def chunk_text(
    text: str,
    max_size: int = CHUNK_SIZE,
    overlap_size: int = CHUNK_OVERLAP,
) -> list[str]:
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        if len(sent) > max_size:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            start = 0
            while start < len(sent):
                end = min(start + max_size, len(sent))
                if end < len(sent):
                    space = sent.rfind(" ", start + max_size // 2, end)
                    if space != -1:
                        end = space
                piece = sent[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(sent):
                    break
                start = max(end - overlap_size, start + 1)
            continue

        added_len = len(sent) + (1 if current else 0)
        if current and current_len + added_len > max_size:
            chunks.append(" ".join(current))

            overlap_sents: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                extra = len(prev) + (1 if overlap_sents else 0)
                if overlap_len + extra > overlap_size:
                    break
                overlap_sents.insert(0, prev)
                overlap_len += extra
            current = overlap_sents
            current_len = overlap_len

        current.append(sent)
        current_len += len(sent) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))

    return chunks


class ExtractedNode(BaseModel):
    id: str = Field(description="Short canonical snake_case ID")
    label: str = Field(
        description="Contract, Party, Clause, LegalConcept, Requirement, or GoverningLaw"
    )
    name: str = Field(description="Readable name")
    doc_name: str
    page_number: int
    chunk_id: int


class ExtractedEdge(BaseModel):
    source: str = Field(description="Source node id")
    target: str = Field(description="Target node id")
    relation: str = Field(description="UPPER_SNAKE_CASE relation type")
    evidence: str = Field(description="Short supporting phrase under 140 chars")
    doc_name: str
    page_number: int
    chunk_id: int


class ExtractionResult(BaseModel):
    nodes: list[ExtractedNode] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)


def _normalize_id(raw: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")


def _normalize_relation(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9_]+", "_", raw.upper()).strip("_")
    if not cleaned or not re.fullmatch(r"[A-Z][A-Z0-9_]*", cleaned):
        return "RELATED_TO"
    return cleaned


def _safe_label(raw: str) -> str:
    cleaned = raw.strip()
    return cleaned if cleaned in ALLOWED_LABELS else "Entity"


def _keyword_score(text: str) -> int:
    lowered = text.lower()
    return sum(1 for kw in GRAPH_KEYWORDS if kw in lowered)


def _parse_extraction_json(raw_text: str) -> ExtractionResult:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model response did not contain a JSON object.")
    return ExtractionResult.model_validate_json(cleaned[start : end + 1])


def _extract_and_load_graph_for_upload(
    doc_name: str,
    chunks: list[dict],
) -> tuple[int, int, str | None]:
    try:
        genai_client = _get_gemini_client()
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "Gemini is unavailable."
        return 0, 0, detail
    driver = _get_neo4j_driver()
    if driver is None:
        return 0, 0, "Neo4j is not connected; skipped knowledge graph extraction."

    ranked = sorted(chunks, key=lambda c: (-_keyword_score(c["text"]), c["chunk_id"]))
    selected = ranked[:MAX_GRAPH_CHUNKS]
    batch_size = 6
    node_map: dict[str, dict] = {}
    edge_seen: set[tuple[str, str, str]] = set()
    edges: list[dict] = []

    try:
        for start in range(0, len(selected), batch_size):
            batch = selected[start : start + batch_size]
            blocks = [
                f"[doc_name={ch['doc_name']} | page_number={ch['page_number']} | chunk_id={ch['chunk_id']}]\n{ch['text']}"
                for ch in batch
            ]
            prompt = (
                "You are a legal knowledge-graph extractor.\n"
                "Extract ONLY facts explicitly stated in the contract excerpts below.\n"
                "Return ONLY valid JSON matching this exact schema (no prose, no markdown):\n"
                "{\n"
                '  "nodes": [{"id": "snake_case_id", "label": "Contract|Party|Clause|LegalConcept|Requirement|GoverningLaw", "name": "Readable Name", "doc_name": "exact_filename.pdf", "page_number": 1, "chunk_id": 0}],\n'
                '  "edges": [{"source": "node_id", "target": "node_id", "relation": "UPPER_SNAKE_CASE", "evidence": "short phrase under 140 chars", "doc_name": "exact_filename.pdf", "page_number": 1, "chunk_id": 0}]\n'
                "}\n"
                "Guidelines:\n"
                "- Include 1 Contract node per document using a short unique id.\n"
                "- Reuse identical node ids when the same clause, party, or concept appears multiple times.\n"
                "- Prefer concrete relations like HAS_CLAUSE, REFERENCES, REQUIRES_NOTICE, TERMINATED_FOR, RENEWAL_TERM, GOVERNED_BY, OBLIGATES, EXEMPTS, APPLIES_TO.\n"
                "- Every edge source and target MUST match a node id in your nodes list.\n"
                "- Keep doc_name, page_number, and chunk_id exact from the excerpt header.\n"
                "- Aim for 6 to 14 high-value nodes and 6 to 16 edges per batch.\n\n"
                "Excerpts:\n" + "\n\n---\n\n".join(blocks)
            )
            interaction = genai_client.interactions.create(
                model=app.state.model_name,
                input=prompt,
            )
            parsed = _parse_extraction_json((interaction.output_text or "").strip())

            for node in parsed.nodes:
                nid = _normalize_id(node.id)
                if not nid or nid in node_map:
                    continue
                node_map[nid] = {
                    "id": nid,
                    "label": _safe_label(node.label),
                    "name": node.name.strip(),
                    "doc_name": doc_name,
                    "page_number": int(node.page_number),
                    "chunk_id": int(node.chunk_id),
                }

            for edge in parsed.edges:
                src = _normalize_id(edge.source)
                tgt = _normalize_id(edge.target)
                rel = _normalize_relation(edge.relation)
                if src not in node_map or tgt not in node_map or src == tgt:
                    continue
                key = (src, tgt, rel)
                if key in edge_seen:
                    continue
                edge_seen.add(key)
                edges.append(
                    {
                        "source": src,
                        "target": tgt,
                        "relation": rel,
                        "evidence": edge.evidence.strip()[:140],
                        "doc_name": doc_name,
                        "page_number": int(edge.page_number),
                        "chunk_id": int(edge.chunk_id),
                    }
                )

            if start + batch_size < len(selected):
                time.sleep(1.5)

        if not node_map and not edges:
            return 0, 0, None

        nodes_added = 0
        edges_added = 0
        with driver.session(database=_env("NEO4J_DATABASE") or None) as session:
            # On re-upload, clear prior uploaded relationships for this doc first
            session.run(
                _neo4j_query(
                    "MATCH ()-[r]->() WHERE r.doc_name = $doc_name "
                    "AND r.is_uploaded = true DELETE r"
                ),
                doc_name=doc_name,
            )
            session.run(
                _neo4j_query(
                    "MATCH (n:Entity) WHERE n.is_uploaded = true "
                    "AND NOT (n)--() DELETE n"
                )
            )

            for node in node_map.values():
                label = _safe_label(node["label"])
                set_label = f"n:{label}, " if label != "Entity" else ""
                query = (
                    "MERGE (n:Entity {id: $id}) "
                    "ON CREATE SET n.is_uploaded = true, "
                    f"              {set_label}n.name = $name, "
                    "              n.entity_type = $entity_type, "
                    "              n.doc_name = $doc_name, "
                    "              n.page_number = $page_number, "
                    "              n.chunk_id = $chunk_id "
                    "RETURN (n.is_uploaded = true AND n.doc_name = $doc_name) AS is_new_here"
                )
                rec = session.run(
                    _neo4j_query(query),
                    id=node["id"],
                    name=node["name"],
                    entity_type=label,
                    doc_name=node["doc_name"],
                    page_number=node["page_number"],
                    chunk_id=node["chunk_id"],
                ).single()
                if rec and rec["is_new_here"]:
                    nodes_added += 1

            for edge in edges:
                rel = _normalize_relation(edge["relation"])
                query = (
                    "MATCH (s:Entity {id: $source}) "
                    "MATCH (t:Entity {id: $target}) "
                    f"MERGE (s)-[r:{rel} {{doc_name: $doc_name}}]->(t) "
                    "SET r.evidence = $evidence, "
                    "    r.doc_name = $doc_name, "
                    "    r.page_number = $page_number, "
                    "    r.chunk_id = $chunk_id, "
                    "    r.is_uploaded = true"
                )
                session.run(
                    _neo4j_query(query),
                    source=edge["source"],
                    target=edge["target"],
                    evidence=edge["evidence"],
                    doc_name=edge["doc_name"],
                    page_number=edge["page_number"],
                    chunk_id=edge["chunk_id"],
                )
                edges_added += 1

        return nodes_added, edges_added, None
    except Exception as exc:
        _record_error("gemini", exc)
        return 0, 0, f"Graph extraction failed ({_exception_type(exc)})."


def _process_pdf_upload(
    safe_name: str,
    raw_bytes: bytes,
    extract_graph: bool,
) -> dict:
    try:
        import pymupdf
    except Exception as exc:
        _record_error("pdf", exc)
        raise HTTPException(
            status_code=503,
            detail="PDF processing is unavailable. Please try again later.",
        ) from None

    # Validate readable PDF and extract text per 1-indexed page
    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception:
        raise HTTPException(status_code=415, detail="Invalid or corrupted PDF file.") from None

    try:
        if doc.is_encrypted:
            raise HTTPException(
                status_code=422,
                detail="Encrypted PDFs are not supported. Please upload an unlocked text-based PDF.",
            )
        page_count = len(doc)
        chunks: list[dict] = []
        chunk_idx = 0
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            if not text.strip():
                continue
            for piece in chunk_text(text):
                chunks.append(
                    {
                        "doc_name": safe_name,
                        "page_number": page_num,
                        "chunk_id": chunk_idx,
                        "text": piece,
                        "is_uploaded": True,
                    }
                )
                chunk_idx += 1
    finally:
        doc.close()

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in this PDF. Scanned/image-only PDFs are not supported yet.",
        )

    dense_model, sparse_model = _get_embedders()
    qdrant = _get_qdrant_client()

    # Write file into isolated data/uploads/
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = (UPLOADS_DIR / safe_name).resolve()
    if target_path.parent != UPLOADS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid upload path.")
    target_path.write_bytes(raw_bytes)

    doc_filter = models.Filter(
        must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=safe_name))]
    )

    with _REQUEST_LOCK:
        # Remove any stale chunks if re-uploading an existing user file
        qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(filter=doc_filter),
        )

        for start in range(0, len(chunks), UPLOAD_BATCH_SIZE):
            batch = chunks[start : start + UPLOAD_BATCH_SIZE]
            texts = [c["text"] for c in batch]
            dense_vectors = list(dense_model.embed(texts))
            sparse_vectors = list(sparse_model.embed(texts))

            points = []
            for ch, d_vec, s_vec in zip(batch, dense_vectors, sparse_vectors):
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{ch['doc_name']}:p{ch['page_number']}:c{ch['chunk_id']}",
                    )
                )
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector={
                            "dense": d_vec.tolist(),
                            "bm25": models.SparseVector(
                                indices=s_vec.indices.tolist(),
                                values=s_vec.values.tolist(),
                            ),
                        },
                        payload=ch,
                    )
                )
            qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

    nodes_added = 0
    edges_added = 0
    graph_error: str | None = None
    if extract_graph:
        nodes_added, edges_added, graph_error = _extract_and_load_graph_for_upload(
            safe_name, chunks
        )

    return {
        "doc_name": safe_name,
        "size_kb": round(len(raw_bytes) / 1024, 1),
        "pages": page_count,
        "chunk_count": len(chunks),
        "graph_nodes_added": nodes_added,
        "graph_edges_added": edges_added,
        "graph_error": graph_error,
    }


def _run_mutation(operation, *args):
    with _MUTATION_LOCK:
        return operation(*args)


def _delete_uploaded_document(safe_name: str) -> dict:
    starter_path = (DATA_DIR / safe_name).resolve()
    if starter_path.parent == DATA_DIR.resolve() and starter_path.is_file():
        raise HTTPException(
            status_code=403,
            detail="Starter benchmark contracts cannot be deleted.",
        )

    upload_path = (UPLOADS_DIR / safe_name).resolve()
    if not UPLOADS_DIR.exists() or upload_path.parent != UPLOADS_DIR.resolve() or not upload_path.is_file():
        raise HTTPException(status_code=404, detail="Uploaded PDF not found.")

    doc_filter = models.Filter(
        must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=safe_name))]
    )

    qdrant = _get_qdrant_client()
    with _REQUEST_LOCK:
        before = qdrant.count(
            collection_name=COLLECTION_NAME,
            count_filter=doc_filter,
            exact=True,
        ).count
        if before > 0:
            qdrant.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(filter=doc_filter),
            )
        after = qdrant.count(
            collection_name=COLLECTION_NAME,
            count_filter=doc_filter,
            exact=True,
        ).count
        qdrant_deleted = max(0, before - after)

    edges_deleted = 0
    nodes_deleted = 0
    graph_cleanup_note = None
    driver = _get_neo4j_driver()
    if driver is not None:
        try:
            driver.verify_connectivity()
        except Exception as exc:
            _record_error("neo4j", exc)
            graph_cleanup_note = (
                "Neo4j is unreachable; graph cleanup was skipped. Retry deletion "
                "when Neo4j is available."
            )
        else:
            try:
                with driver.session(database=_env("NEO4J_DATABASE") or None) as session:
                    edge_rec = session.run(
                        _neo4j_query(
                            "MATCH ()-[r]->() WHERE r.doc_name = $doc_name "
                            "AND r.is_uploaded = true "
                            "WITH r, count(r) AS cnt DELETE r RETURN sum(cnt) AS deleted"
                        ),
                        doc_name=safe_name,
                    ).single()
                    if edge_rec and edge_rec["deleted"]:
                        edges_deleted = int(edge_rec["deleted"])

                    node_rec = session.run(
                        _neo4j_query(
                            "MATCH (n:Entity) WHERE n.is_uploaded = true AND NOT (n)--() "
                            "WITH n, count(n) AS cnt DELETE n RETURN sum(cnt) AS deleted"
                        )
                    ).single()
                    if node_rec and node_rec["deleted"]:
                        nodes_deleted = int(node_rec["deleted"])
                _clear_error("neo4j")
            except Exception as exc:
                _record_error("neo4j", exc)
                print(
                    f"Neo4j document cleanup failed ({_exception_type(exc)}).",
                    flush=True,
                )
                raise HTTPException(
                    status_code=502,
                    detail="Neo4j cleanup failed. Retry deleting this document.",
                ) from None
    else:
        graph_cleanup_note = (
            "Neo4j is unavailable or not configured; graph cleanup could not run."
        )

    upload_path.unlink()

    result = {
        "deleted": safe_name,
        "qdrant_deleted": qdrant_deleted,
        "graph_edges_deleted": edges_deleted,
        "graph_nodes_deleted": nodes_deleted,
    }
    if graph_cleanup_note:
        result["graph_cleanup_note"] = graph_cleanup_note
    return result


@app.get("/api/documents")
def list_documents():
    docs = []
    sources: list[tuple[Path, bool]] = []
    if DATA_DIR.exists():
        sources.extend((pdf, False) for pdf in sorted(DATA_DIR.glob("*.pdf")))
    if UPLOADS_DIR.exists():
        sources.extend((pdf, True) for pdf in sorted(UPLOADS_DIR.glob("*.pdf")))

    if not sources:
        # Fallback when starter PDFs are not bundled on disk: derive from Qdrant payloads
        counts: Counter[str] = Counter()
        uploaded_flags: dict[str, bool] = {}
        try:
            qdrant = _get_qdrant_client()
            with _REQUEST_LOCK:
                offset = None
                while True:
                    points, next_offset = qdrant.scroll(
                        collection_name=COLLECTION_NAME,
                        limit=256,
                        offset=offset,
                        with_payload=True,
                        with_vectors=False,
                    )
                    for pt in points:
                        payload = pt.payload or {}
                        name = str(payload.get("doc_name", "")).strip()
                        if name:
                            counts[name] += 1
                            uploaded_flags[name] = bool(payload.get("is_uploaded", False))
                    if next_offset is None:
                        break
                    offset = next_offset
        except Exception as exc:
            _record_error("qdrant", exc)
        return {
            "documents": [
                {
                    "doc_name": name,
                    "size_kb": 0.0,
                    "chunk_count": counts[name],
                    "is_uploaded": uploaded_flags.get(name, False),
                }
                for name in sorted(counts)
            ]
        }

    for pdf, is_uploaded in sources:
        doc_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_name",
                    match=models.MatchValue(value=pdf.name),
                )
            ]
        )
        chunk_count = 0
        try:
            qdrant = _get_qdrant_client()
            with _REQUEST_LOCK:
                count_res = qdrant.count(
                    collection_name=COLLECTION_NAME,
                    count_filter=doc_filter,
                    exact=True,
                )
            chunk_count = count_res.count
        except Exception as exc:
            _record_error("qdrant", exc)
        try:
            size_kb = round(pdf.stat().st_size / 1024, 1)
        except OSError as exc:
            _record_error("documents", exc)
            size_kb = 0.0
        docs.append(
            {
                "doc_name": pdf.name,
                "size_kb": size_kb,
                "chunk_count": chunk_count,
                "is_uploaded": is_uploaded,
            }
        )
    return {"documents": docs}


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    extract_graph: bool = Form(default=False),
):
    if not app.state.upload_enabled:
        raise HTTPException(
            status_code=403,
            detail="Live PDF uploads are disabled on this public demo.",
        )

    raw_name = (file.filename or "").strip()
    safe_name = Path(raw_name).name
    if not safe_name or safe_name != raw_name:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Only .pdf files are allowed.",
        )

    starter_path = (DATA_DIR / safe_name).resolve()
    if starter_path.parent == DATA_DIR.resolve() and starter_path.is_file():
        raise HTTPException(
            status_code=409,
            detail=f"'{safe_name}' matches a starter benchmark contract and cannot be overwritten.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 20 MB upload limit.",
        )

    if not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=415,
            detail="File does not appear to be a valid PDF (missing %PDF- header).",
        )

    return await asyncio.to_thread(
        _run_mutation,
        _process_pdf_upload,
        safe_name,
        raw_bytes,
        extract_graph,
    )


@app.delete("/api/documents/{doc_name}")
async def delete_document(doc_name: str):
    if not app.state.upload_enabled:
        raise HTTPException(
            status_code=403,
            detail="Live PDF uploads are disabled on this public demo.",
        )

    safe_name = Path(doc_name).name
    if not safe_name or safe_name != doc_name or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")

    return await asyncio.to_thread(
        _run_mutation,
        _delete_uploaded_document,
        safe_name,
    )


@app.get("/api/graph")
def get_graph(
    doc_name: str | None = None,
    limit: int = Query(default=150, ge=1, le=500),
):
    driver = _get_neo4j_driver()
    if driver is None:
        return _load_local_graph_fallback(doc_name, limit)

    cypher = """
    MATCH (s:Entity)-[r]->(t:Entity)
    WHERE $doc_name IS NULL OR r.doc_name = $doc_name OR s.doc_name = $doc_name OR t.doc_name = $doc_name
    RETURN
      s.id AS source_id,
      s.name AS source_name,
      coalesce(s.entity_type, 'Entity') AS source_label,
      coalesce(s.doc_name, 'unknown') AS source_doc,
      coalesce(s.page_number, 0) AS source_page,
      type(r) AS relation,
      t.id AS target_id,
      t.name AS target_name,
      coalesce(t.entity_type, 'Entity') AS target_label,
      coalesce(t.doc_name, 'unknown') AS target_doc,
      coalesce(t.page_number, 0) AS target_page,
      coalesce(r.evidence, '') AS evidence,
      coalesce(r.doc_name, 'unknown') AS doc_name,
      coalesce(r.page_number, 0) AS page_number
    LIMIT $limit
    """

    try:
        with driver.session(database=_env("NEO4J_DATABASE") or None) as session:
            rows = [
                dict(rec)
                for rec in session.run(
                    _neo4j_query(cypher),
                    doc_name=doc_name,
                    limit=limit,
                )
            ]
        subgraph = _build_subgraph(rows)
        _clear_error("neo4j")
        return {"source": "neo4j", **subgraph}
    except Exception as exc:
        _record_error("neo4j", exc)
        return _load_local_graph_fallback(doc_name, limit)


@app.get("/api/pdf/{doc_name}")
def get_pdf(doc_name: str):
    safe_name = Path(doc_name).name
    if safe_name != doc_name or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")

    starter_path = (DATA_DIR / safe_name).resolve()
    if starter_path.parent == DATA_DIR.resolve() and starter_path.is_file():
        return FileResponse(
            path=starter_path,
            media_type="application/pdf",
            filename=safe_name,
            content_disposition_type="inline",
        )

    if UPLOADS_DIR.exists():
        upload_path = (UPLOADS_DIR / safe_name).resolve()
        if upload_path.parent == UPLOADS_DIR.resolve() and upload_path.is_file():
            return FileResponse(
                path=upload_path,
                media_type="application/pdf",
                filename=safe_name,
                content_disposition_type="inline",
            )

    raise HTTPException(status_code=404, detail="PDF not found.")


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question.strip()
    if len(question) < 3:
        raise HTTPException(status_code=400, detail="Question must be at least 3 characters.")
    if len(question) > 500:
        raise HTTPException(status_code=400, detail="Question must be 500 characters or fewer.")

    genai_client = _get_gemini_client()

    t0 = time.perf_counter()
    doc_filter = req.doc_name.strip() if req.doc_name else None
    keywords = extract_keywords(question)

    try:
        chunks, reranked = retrieve_and_rerank(
            question,
            doc_filter=doc_filter,
            top_k=req.top_k,
        )
    except HTTPException:
        raise
    except Exception as exc:
        _record_error("qdrant", exc)
        raise HTTPException(
            status_code=503,
            detail="Hybrid search is temporarily unavailable. Please try again later.",
        ) from None
    if not chunks:
        return AskResponse(
            question=question,
            answer="No matching excerpts were found for that filter and question.",
            model=app.state.model_name,
            used_graph=req.use_graph,
            doc_filter=doc_filter,
            reranked=reranked,
            keywords=keywords,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            sources=[],
            graph_facts=[],
            subgraph=SubgraphPayload(nodes=[], edges=[]),
        )

    raw_facts = (
        fetch_graph_facts(question, chunks, doc_filter=doc_filter) if req.use_graph else []
    )
    subgraph_dict = _build_subgraph(raw_facts)

    context_blocks = [
        f"[Text Source {ch['rank']}] File: {ch['doc_name']} | Page: {ch['page_number']}\n{ch['text']}"
        for ch in chunks
    ]

    if req.use_graph and raw_facts:
        graph_lines = []
        for f in raw_facts:
            line = (
                f"({f['source_name']}) -[{f['relation']}]-> ({f['target_name']}) "
                f"[{f['doc_name']}, Page {f['page_number']}]"
            )
            if f["evidence"]:
                line += f" | Evidence: {f['evidence']}"
            graph_lines.append(line)
        graph_section = "\n".join(graph_lines)
        mode_instruction = (
            "Answer using BOTH the text excerpts AND the Neo4j Knowledge Graph Facts below.\n"
            "2. Treat the Neo4j Knowledge Graph Facts (including their verbatim evidence snippets and [doc_name, Page X] provenance) as verified primary evidence extracted directly from the contracts.\n"
            "3. Explicitly connect related clauses/criteria surfaced by the Knowledge Graph, and do NOT claim information is missing or cut off if it appears in the Neo4j Knowledge Graph Facts.\n"
        )
    else:
        graph_section = "Graph retrieval disabled or no linked graph facts found."
        mode_instruction = (
            "Answer ONLY using the text excerpts below.\n"
            "2. Only cite relationships explicitly stated in the text excerpts.\n"
        )

    prompt = (
        "You are a precise legal compliance assistant powered by Hybrid GraphRAG.\n"
        + mode_instruction
        + "Rules:\n"
        "1. Cite every factual claim inline as [doc_name, Page X].\n"
        "3. Do not guess or invent missing details.\n"
        "4. If evidence is missing or cut off, state that clearly.\n\n"
        "Text Excerpts:\n"
        + "\n\n---\n\n".join(context_blocks)
        + "\n\nKnowledge Graph Relationships:\n"
        + graph_section
        + f"\n\nQuestion: {question}\n\nGrounded Answer:"
    )

    try:
        interaction = genai_client.interactions.create(
            model=app.state.model_name,
            input=prompt,
        )
        _clear_error("gemini")
        answer_text = (interaction.output_text or "").strip()
    except Exception as exc:
        _record_error("gemini", exc)
        raise HTTPException(
            status_code=502,
            detail=f"Gemini generation failed ({_exception_type(exc)}).",
        ) from None

    graph_facts = [
        GraphFact(
            source_id=f["source_id"],
            source_name=f["source_name"],
            source_label=f["source_label"],
            relation=f["relation"],
            target_id=f["target_id"],
            target_name=f["target_name"],
            target_label=f["target_label"],
            evidence=f["evidence"],
            doc_name=f["doc_name"],
            page_number=int(f["page_number"]),
        )
        for f in raw_facts
    ]

    return AskResponse(
        question=question,
        answer=answer_text,
        model=app.state.model_name,
        used_graph=req.use_graph,
        doc_filter=doc_filter,
        reranked=reranked,
        keywords=keywords,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        sources=[SourceChunk(**ch) for ch in chunks],
        graph_facts=graph_facts,
        subgraph=SubgraphPayload(**subgraph_dict),
    )
