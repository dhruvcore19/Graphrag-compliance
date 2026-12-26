import sys
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

STORAGE_PATH = "qdrant_storage"
COLLECTION_NAME = "contracts_baseline"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def search_contracts(question: str, top_k: int = 3) -> None:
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

    print(f"\nQuestion: {question}")
    print(f"Top {len(response.points)} matching excerpts:\n")

    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        print(f"{rank}. [Score: {point.score:.4f}] {payload.get('doc_name')} (Page {payload.get('page_number')})")
        print(f"   \"{payload.get('text', '')}\"")
        print()


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask a question about your contracts: ").strip()
    if question:
        search_contracts(question)
