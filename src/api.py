import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import truststore
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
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
STORAGE_PATH = str(BASE_DIR / "qdrant_storage")
GRAPH_JSON_PATH = BASE_DIR / "outputs" / "knowledge_graph.json"

COLLECTION_NAME = "contracts_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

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
    question: str = Field(..., min_length=3, max_length=1000)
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
    truststore.inject_into_ssl()

    app.state.lock = threading.Lock()
    app.state.model_name = (
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    )
    app.state.dense_model = TextEmbedding(model_name=DENSE_MODEL)
    app.state.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    app.state.reranker = TextCrossEncoder(model_name=RERANK_MODEL)
    app.state.qdrant = QdrantClient(path=STORAGE_PATH)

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
        app.state.qdrant.close()
        if app.state.neo4j_driver is not None:
            app.state.neo4j_driver.close()


app = FastAPI(
    title="GraphRAG Legal Compliance API",
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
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
        "neo4j_connected": neo4j_ok,
        "gemini_configured": app.state.genai_client is not None,
        "model": app.state.model_name,
    }


@app.get("/api/documents")
def list_documents():
    if not DATA_DIR.exists():
        return {"documents": []}

    docs = []
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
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
            }
        )
    return {"documents": docs}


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

    pdf_path = (DATA_DIR / safe_name).resolve()
    if pdf_path.parent != DATA_DIR.resolve() or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="PDF not found.")

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=safe_name,
        content_disposition_type="inline",
    )


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if app.state.genai_client is None:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is missing in .env.")

    t0 = time.perf_counter()
    question = req.question.strip()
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
