import os
import sys

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from google import genai
from qdrant_client import QdrantClient, models

load_dotenv()

STORAGE_PATH = "qdrant_storage"
COLLECTION_NAME = "contracts_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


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
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=candidate_k,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="bm25",
                    limit=candidate_k,
                ),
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
                "rrf_score": point.score,
                "doc_name": payload.get("doc_name", "unknown"),
                "page_number": payload.get("page_number", "?"),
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


def ask_v2(question: str, top_k: int = 4) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"

    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        print("Error: Open .env and replace PASTE_YOUR_KEY_HERE with your Gemini API key.")
        return

    chunks = retrieve_and_rerank(question, top_k=top_k)
    if not chunks:
        print("No matching excerpts found.")
        return

    print(f"\n=== Top {len(chunks)} Reranked Sources ===")
    context_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        print(
            f"{idx}. [Rerank: {ch['rerank_score']:+.2f} | was RRF #{ch['rrf_rank']}] "
            f"{ch['doc_name']} (Page {ch['page_number']})"
        )
        context_blocks.append(
            f"[Source {idx}] File: {ch['doc_name']} | Page: {ch['page_number']}\n{ch['text']}"
        )

    prompt = (
        "You are a precise legal compliance assistant. "
        "Answer ONLY using the excerpts below.\n"
        "Rules:\n"
        "1. Cite every claim inline as [doc_name, Page X].\n"
        "2. Do not guess or invent missing details.\n"
        "3. If an excerpt appears cut off or lacks the answer, explicitly say so.\n\n"
        "Excerpts:\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}\n\nAnswer:"
    )

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model=model_name,
        input=prompt,
    )
    print("\n=== Cited Answer (v2 Hybrid + Rerank) ===")
    print((interaction.output_text or "").strip())


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask a question about your contracts: ").strip()
    if question:
        ask_v2(question)
