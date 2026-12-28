import asyncio
import gzip
import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import truststore
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from google import genai
from neo4j import GraphDatabase
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
STORAGE_PATH = str(BASE_DIR / "qdrant_storage")
SEED_PATH = BASE_DIR / "outputs" / "qdrant_seed.json.gz"
GRAPH_JSON_PATH = BASE_DIR / "outputs" / "knowledge_graph.json"

_MEMORY_QDRANT: QdrantClient | None = None
_MEMORY_LOCK = threading.Lock()


def _is_memory_mode() -> bool:
    if os.getenv("QDRANT_URL", "").strip():
        return False
    mode = os.getenv("QDRANT_MODE", "").strip().lower()
    if mode == "memory" or os.getenv("VERCEL"):
        return True
    return not Path(STORAGE_PATH).exists()


def _is_upload_enabled() -> bool:
    raw = os.getenv("ENABLE_LIVE_UPLOAD", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return not (bool(os.getenv("VERCEL")) or _is_memory_mode())


def _load_memory_qdrant() -> QdrantClient:
    global _MEMORY_QDRANT
    with _MEMORY_LOCK:
        if _MEMORY_QDRANT is not None:
            return _MEMORY_QDRANT

        client = QdrantClient(":memory:")
        if not SEED_PATH.exists():
            raise RuntimeError(f"Qdrant seed file not found at {SEED_PATH}")

        with gzip.open(SEED_PATH, "rb") as fh:
            seed = json.loads(fh.read().decode("utf-8"))

        schema = seed["schema"]
        dense_cfg = schema["dense"]
        sparse_cfg = schema["sparse"]
        distance = models.Distance(dense_cfg["distance"])
        modifier = (
            models.Modifier(sparse_cfg["modifier"])
            if sparse_cfg.get("modifier") is not None
            else None
        )

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                dense_cfg["name"]: models.VectorParams(
                    size=int(dense_cfg["size"]),
                    distance=distance,
                )
            },
            sparse_vectors_config={
                sparse_cfg["name"]: models.SparseVectorParams(modifier=modifier)
            },
        )

        points = seed.get("points", [])
        batch_size = 64
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            structs = [
                models.PointStruct(
                    id=pt["id"],
                    vector={
                        dense_cfg["name"]: pt["vector"][dense_cfg["name"]],
                        sparse_cfg["name"]: models.SparseVector(
                            indices=pt["vector"][sparse_cfg["name"]]["indices"],
                            values=pt["vector"][sparse_cfg["name"]]["values"],
                        ),
                    },
                    payload=pt["payload"],
                )
                for pt in batch
            ]
            client.upsert(collection_name=COLLECTION_NAME, points=structs)

        print(f"Loaded {len(points)} starter chunks into in-memory Qdrant from {SEED_PATH.name}.")
        _MEMORY_QDRANT = client
        return client


def _init_qdrant_client() -> tuple[QdrantClient, str]:
    qdrant_url = os.getenv("QDRANT_URL", "").strip()
    if qdrant_url:
        api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
        return QdrantClient(url=qdrant_url, api_key=api_key), "remote"
    if _is_memory_mode():
        return _load_memory_qdrant(), "memory"
    return QdrantClient(path=STORAGE_PATH), "disk"

COLLECTION_NAME = "contracts_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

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
    uri = os.getenv("NEO4J_URI", "").strip()
    username = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    return bool(
        uri and username and password and "PASTE_" not in uri and "PASTE_" not in password
    )


def _gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return "" if (not key or key == "PASTE_YOUR_KEY_HERE") else key


def _load_local_graph_fallback(doc_name: str | None, limit: int) -> dict:
    if not GRAPH_JSON_PATH.exists():
        return {"source": "unavailable", "nodes": [], "edges": []}

    raw = json.loads(GRAPH_JSON_PATH.read_text(encoding="utf-8"))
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
async def lifespan(app: FastAPI):
    try:
        truststore.inject_into_ssl()
    except Exception as exc:
        print(f"Warning: truststore SSL injection skipped ({type(exc).__name__}): {exc}")

    if os.getenv("VERCEL") and not os.getenv("FASTEMBED_CACHE_PATH"):
        os.environ["FASTEMBED_CACHE_PATH"] = "/tmp/fastembed_cache"

    app.state.lock = threading.Lock()
    app.state.model_name = (
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    )
    app.state.dense_model = TextEmbedding(model_name=DENSE_MODEL)
    app.state.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    app.state.reranker = TextCrossEncoder(model_name=RERANK_MODEL)
    app.state.qdrant, app.state.qdrant_mode = _init_qdrant_client()
    app.state.upload_enabled = _is_upload_enabled()

    api_key = _gemini_key()
    app.state.genai_client = genai.Client(api_key=api_key) if api_key else None

    app.state.neo4j_driver = None
    app.state.neo4j_database = os.getenv("NEO4J_DATABASE", "").strip() or None
    if _neo4j_configured():
        try:
            driver = GraphDatabase.driver(
                os.getenv("NEO4J_URI", "").strip(),
                auth=(
                    os.getenv("NEO4J_USERNAME", "").strip(),
                    os.getenv("NEO4J_PASSWORD", "").strip(),
                ),
            )
            driver.verify_connectivity()
            app.state.neo4j_driver = driver
        except Exception as exc:
            print(f"Warning: Neo4j unavailable at startup ({type(exc).__name__}): {exc}")

    try:
        yield
    finally:
        if app.state.qdrant_mode != "memory":
            app.state.qdrant.close()
        if app.state.neo4j_driver is not None:
            app.state.neo4j_driver.close()


app = FastAPI(
    title="GraphRAG Legal Compliance API",
    version="0.5.0",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_extra_origins_raw = os.getenv("ALLOWED_ORIGINS", "").strip()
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
) -> list[dict]:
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

    with app.state.lock:
        dense_query = next(app.state.dense_model.query_embed(question)).tolist()
        sparse_raw = next(app.state.sparse_model.query_embed(question))
        sparse_query = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        response = app.state.qdrant.query_points(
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
            return []

        scores = list(app.state.reranker.rerank(question, [c["text"] for c in candidates]))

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
    return top_chunks


def fetch_graph_facts(
    question: str,
    chunks: list[dict],
    doc_filter: str | None = None,
    limit: int = 20,
) -> list[dict]:
    driver = app.state.neo4j_driver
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
        with driver.session(database=app.state.neo4j_database) as session:
            result = session.run(
                cypher,
                doc_filter=doc_filter,
                doc_pages=doc_pages,
                keywords=keywords,
                limit=limit,
            )
            return [dict(record) for record in result]
    except Exception as exc:
        print(f"Warning: Neo4j query failed ({type(exc).__name__}): {exc}")
        return []


@app.get("/api/health")
def health():
    with app.state.lock:
        info = app.state.qdrant.get_collection(COLLECTION_NAME)
        points_count = info.points_count or 0

    neo4j_ok = False
    if app.state.neo4j_driver is not None:
        try:
            app.state.neo4j_driver.verify_connectivity()
            neo4j_ok = True
        except Exception:
            neo4j_ok = False

    return {
        "status": "ok",
        "collection": COLLECTION_NAME,
        "qdrant_chunks": points_count,
        "qdrant_mode": app.state.qdrant_mode,
        "neo4j_connected": neo4j_ok,
        "gemini_configured": app.state.genai_client is not None,
        "model": app.state.model_name,
        "upload_enabled": app.state.upload_enabled,
    }


@app.get("/api/keepalive")
def keepalive():
    qdrant_ok = False
    points_count = 0
    try:
        with app.state.lock:
            info = app.state.qdrant.get_collection(COLLECTION_NAME)
            points_count = info.points_count or 0
            qdrant_ok = True
    except Exception:
        qdrant_ok = False

    neo4j_ok = False
    if app.state.neo4j_driver is not None:
        try:
            with app.state.neo4j_driver.session(database=app.state.neo4j_database) as session:
                rec = session.run("RETURN 1 AS ok").single()
                neo4j_ok = bool(rec and rec["ok"] == 1)
        except Exception:
            neo4j_ok = False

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
    if app.state.genai_client is None:
        return 0, 0, "Gemini API is not configured; skipped knowledge graph extraction."
    if app.state.neo4j_driver is None:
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
            interaction = app.state.genai_client.interactions.create(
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
        with app.state.neo4j_driver.session(database=app.state.neo4j_database) as session:
            # On re-upload, clear prior uploaded relationships for this doc first
            session.run(
                "MATCH ()-[r]->() WHERE r.doc_name = $doc_name AND r.is_uploaded = true DELETE r",
                doc_name=doc_name,
            )
            session.run(
                "MATCH (n:Entity) WHERE n.is_uploaded = true AND NOT (n)--() DELETE n"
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
                    query,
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
                    f"MERGE (s)-[r:{rel}]->(t) "
                    "SET r.evidence = $evidence, "
                    "    r.doc_name = $doc_name, "
                    "    r.page_number = $page_number, "
                    "    r.chunk_id = $chunk_id, "
                    "    r.is_uploaded = true"
                )
                session.run(
                    query,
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
        return 0, 0, f"{type(exc).__name__}: {exc}"


def _process_pdf_upload(
    safe_name: str,
    raw_bytes: bytes,
    extract_graph: bool,
) -> dict:
    import pymupdf  # Lazy import so serverless cold starts stay fast

    # Validate readable PDF and extract text per 1-indexed page
    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise HTTPException(status_code=415, detail=f"Invalid or corrupted PDF file: {exc}")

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

    # Write file into isolated data/uploads/
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = (UPLOADS_DIR / safe_name).resolve()
    if target_path.parent != UPLOADS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid upload path.")
    target_path.write_bytes(raw_bytes)

    doc_filter = models.Filter(
        must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=safe_name))]
    )

    with app.state.lock:
        # Remove any stale chunks if re-uploading an existing user file
        app.state.qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(filter=doc_filter),
        )

        for start in range(0, len(chunks), UPLOAD_BATCH_SIZE):
            batch = chunks[start : start + UPLOAD_BATCH_SIZE]
            texts = [c["text"] for c in batch]
            dense_vectors = list(app.state.dense_model.embed(texts))
            sparse_vectors = list(app.state.sparse_model.embed(texts))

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
            app.state.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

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

    with app.state.lock:
        before = app.state.qdrant.count(
            collection_name=COLLECTION_NAME,
            count_filter=doc_filter,
            exact=True,
        ).count
        if before > 0:
            app.state.qdrant.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(filter=doc_filter),
            )
        after = app.state.qdrant.count(
            collection_name=COLLECTION_NAME,
            count_filter=doc_filter,
            exact=True,
        ).count
        qdrant_deleted = max(0, before - after)

    edges_deleted = 0
    nodes_deleted = 0
    if app.state.neo4j_driver is not None:
        try:
            with app.state.neo4j_driver.session(database=app.state.neo4j_database) as session:
                edge_rec = session.run(
                    "MATCH ()-[r]->() WHERE r.doc_name = $doc_name "
                    "WITH r, count(r) AS cnt DELETE r RETURN sum(cnt) AS deleted",
                    doc_name=safe_name,
                ).single()
                if edge_rec and edge_rec["deleted"]:
                    edges_deleted = int(edge_rec["deleted"])

                node_rec = session.run(
                    "MATCH (n:Entity) WHERE n.is_uploaded = true AND NOT (n)--() "
                    "WITH n, count(n) AS cnt DELETE n RETURN sum(cnt) AS deleted"
                ).single()
                if node_rec and node_rec["deleted"]:
                    nodes_deleted = int(node_rec["deleted"])
        except Exception as exc:
            print(f"Warning: Neo4j cleanup failed for {safe_name}: {exc}")

    upload_path.unlink()

    return {
        "deleted": safe_name,
        "qdrant_deleted": qdrant_deleted,
        "graph_edges_deleted": edges_deleted,
        "graph_nodes_deleted": nodes_deleted,
    }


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
        with app.state.lock:
            offset = None
            while True:
                points, next_offset = app.state.qdrant.scroll(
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
        with app.state.lock:
            count_res = app.state.qdrant.count(
                collection_name=COLLECTION_NAME,
                count_filter=doc_filter,
                exact=True,
            )
        docs.append(
            {
                "doc_name": pdf.name,
                "size_kb": round(pdf.stat().st_size / 1024, 1),
                "chunk_count": count_res.count,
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

    return await asyncio.to_thread(_delete_uploaded_document, safe_name)


@app.get("/api/graph")
def get_graph(
    doc_name: str | None = None,
    limit: int = Query(default=150, ge=1, le=500),
):
    driver = app.state.neo4j_driver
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
        with driver.session(database=app.state.neo4j_database) as session:
            rows = [dict(rec) for rec in session.run(cypher, doc_name=doc_name, limit=limit)]
        subgraph = _build_subgraph(rows)
        return {"source": "neo4j", **subgraph}
    except Exception as exc:
        print(f"Warning: falling back to local graph JSON ({type(exc).__name__}): {exc}")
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

    if app.state.genai_client is None:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is missing in .env.")

    t0 = time.perf_counter()
    doc_filter = req.doc_name.strip() if req.doc_name else None
    keywords = extract_keywords(question)

    chunks = retrieve_and_rerank(question, doc_filter=doc_filter, top_k=req.top_k)
    if not chunks:
        return AskResponse(
            question=question,
            answer="No matching excerpts were found for that filter and question.",
            model=app.state.model_name,
            used_graph=req.use_graph,
            doc_filter=doc_filter,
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
        interaction = app.state.genai_client.interactions.create(
            model=app.state.model_name,
            input=prompt,
        )
        answer_text = (interaction.output_text or "").strip()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini generation failed: {exc}")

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
        keywords=keywords,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        sources=[SourceChunk(**ch) for ch in chunks],
        graph_facts=graph_facts,
        subgraph=SubgraphPayload(**subgraph_dict),
    )
