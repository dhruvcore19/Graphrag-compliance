import os
import sys
from dotenv import load_dotenv
from fastembed import TextEmbedding
from google import genai
from qdrant_client import QdrantClient

load_dotenv()

STORAGE_PATH = "qdrant_storage"
COLLECTION_NAME = "contracts_baseline"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def retrieve(question: str, top_k: int = 3) -> list[dict]:
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    query_vector = next(embedder.embed([question])).tolist()

    client = QdrantClient(path=STORAGE_PATH)
    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
    finally:
        client.close()

    return [
        {
            "score": point.score,
            "doc_name": (point.payload or {}).get("doc_name", "unknown"),
            "page_number": (point.payload or {}).get("page_number", "?"),
            "text": (point.payload or {}).get("text", ""),
        }
        for point in response.points
    ]


def ask(question: str, top_k: int = 3) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"

    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        print("Error: Open .env and replace PASTE_YOUR_KEY_HERE with your Gemini API key.")
        return

    chunks = retrieve(question, top_k=top_k)
    print(f"\n=== Retrieved Sources ({len(chunks)}) ===")
    context_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        print(f"{idx}. [Score: {ch['score']:.4f}] {ch['doc_name']} (Page {ch['page_number']})")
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
    print("\n=== Cited Answer ===")
    print((interaction.output_text or "").strip())


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask a question about your contracts: ").strip()
    if question:
        ask(question)
