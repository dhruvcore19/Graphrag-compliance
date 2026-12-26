import os
import re
import sys

import truststore
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from google import genai
from neo4j import GraphDatabase
from qdrant_client import QdrantClient, models

load_dotenv()

STORAGE_PATH = "qdrant_storage"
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


def retrieve_and_rerank(
    question: str,
    candidate_k: int = 15,
    top_k: int = 4,
) -> list[dict]:
    dense_model = TextEmbedding(model_name=DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    dense_query = next(dense_model.query_embed(question)).tolist()
    sparse_raw = next(sparse_model.query_embed(question))
    sparse_query = models.SparseVector(
        indices=sparse_raw.indices.tolist(),
        values=sparse_raw.values.tolist(),
    )

    client = QdrantClient(path=STORAGE_PATH)
    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=dense_query, using="dense", limit=candidate_k),
                models.Prefetch(query=sparse_query, using="bm25", limit=candidate_k),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=candidate_k,
            with_payload=True,
        )
    finally:
        client.close()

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

    print(f"Reranking {len(candidates)} hybrid candidates with {RERANK_MODEL}...")
    reranker = TextCrossEncoder(model_name=RERANK_MODEL)
    scores = list(reranker.rerank(question, [c["text"] for c in candidates]))

    for cand, score in zip(candidates, scores):
        cand["rerank_score"] = float(score)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k]


def fetch_graph_facts(
    question: str,
    chunks: list[dict],
    limit: int = 20,
) -> list[dict]:
    uri = os.getenv("NEO4J_URI", "").strip()
    username = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    database = os.getenv("NEO4J_DATABASE", "").strip() or None

    if not uri or not username or not password or "PASTE_" in uri or "PASTE_" in password:
        print("Warning: Neo4j credentials missing in .env; skipping graph lookup.")
        return []

    seen_pairs = set()
    doc_pages = []
    for ch in chunks:
        pair = (ch["doc_name"], ch["page_number"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            doc_pages.append({"doc_name": pair[0], "page_number": pair[1]})

    keywords = extract_keywords(question)
    print(f"Querying Neo4j (1-2 hops) with keywords={keywords}...")

    cypher = """
    MATCH (seed:Entity)
    WHERE (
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
      startNode(rel).name AS source_name,
      type(rel) AS relation,
      endNode(rel).name AS target_name,
      coalesce(rel.evidence, '') AS evidence,
      coalesce(rel.doc_name, 'unknown') AS doc_name,
      coalesce(rel.page_number, 0) AS page_number
    """

    truststore.inject_into_ssl()
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        with driver.session(database=database) as session:
            result = session.run(
                cypher,
                doc_pages=doc_pages,
                keywords=keywords,
                limit=limit,
            )
            return [dict(record) for record in result]


def ask_v3(question: str, top_k: int = 4) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        print("Error: Open .env and set GEMINI_API_KEY first.")
        return

    chunks = retrieve_and_rerank(question, top_k=top_k)
    if not chunks:
        print("No matching excerpts found.")
        return

    graph_facts = fetch_graph_facts(question, chunks)

    print(f"\n=== Top {len(chunks)} Reranked Vector Sources ===")
    context_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        print(
            f"{idx}. [Rerank: {ch['rerank_score']:+.2f} | was RRF #{ch['rrf_rank']}] "
            f"{ch['doc_name']} (Page {ch['page_number']})"
        )
        context_blocks.append(
            f"[Text Source {idx}] File: {ch['doc_name']} | Page: {ch['page_number']}\n{ch['text']}"
        )

    print(f"\n=== Knowledge Graph Facts ({len(graph_facts)}) ===")
    graph_lines = []
    for idx, fact in enumerate(graph_facts, start=1):
        line = (
            f"({fact['source_name']}) -[{fact['relation']}]-> ({fact['target_name']}) "
            f"[{fact['doc_name']}, Page {fact['page_number']}]"
        )
        if fact["evidence"]:
            line += f" | Evidence: {fact['evidence']}"
        graph_lines.append(line)
        if idx <= 10:
            print(f"{idx}. {line}")
    if len(graph_facts) > 10:
        print(f"... and {len(graph_facts) - 10} more graph facts passed to the LLM.")

    graph_section = "\n".join(graph_lines) if graph_lines else "No linked graph facts found."

    prompt = (
        "You are a precise legal compliance assistant powered by Hybrid GraphRAG.\n"
        "Answer ONLY using the text excerpts AND knowledge graph relationships below.\n"
        "Rules:\n"
        "1. Cite every factual claim inline as [doc_name, Page X].\n"
        "2. Explicitly connect related clauses/criteria surfaced by the Knowledge Graph.\n"
        "3. Do not guess or invent missing details.\n"
        "4. If evidence is missing or cut off, state that clearly.\n\n"
        "Text Excerpts:\n"
        + "\n\n---\n\n".join(context_blocks)
        + "\n\nKnowledge Graph Relationships:\n"
        + graph_section
        + f"\n\nQuestion: {question}\n\nGrounded Answer:"
    )

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(model=model_name, input=prompt)

    print("\n=== Cited Answer (v3 Hybrid GraphRAG) ===")
    print((interaction.output_text or "").strip())


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask a question about your contracts: ").strip()
    if question:
        ask_v3(question)
