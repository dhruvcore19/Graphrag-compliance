from collections import defaultdict
from pathlib import Path
import uuid

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from read_pdfs import load_chunks

STORAGE_PATH = "qdrant_storage"
COLLECTION_NAME = "contracts_baseline"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64


def build_database() -> None:
    chunks = load_chunks()
    if not chunks:
        print("No chunks found. Check that your PDFs are inside data/.")
        return

    print(f"\nLoading embedding model ({EMBED_MODEL})...")
    print("(First run downloads the model once — this may take ~1 minute.)")
    embedder = TextEmbedding(model_name=EMBED_MODEL)

    Path(STORAGE_PATH).mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=STORAGE_PATH)
    collection_ready = False
    page_counters: dict[tuple[str, int], int] = defaultdict(int)

    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [c["text"] for c in batch]
            vectors = list(embedder.embed(texts))

            if not collection_ready:
                vector_size = len(vectors[0])
                if not client.collection_exists(COLLECTION_NAME):
                    client.create_collection(
                        collection_name=COLLECTION_NAME,
                        vectors_config=models.VectorParams(
                            size=vector_size,
                            distance=models.Distance.COSINE,
                        ),
                    )
                    print(f"Created collection '{COLLECTION_NAME}' (dim={vector_size}).")
                else:
                    print(f"Using existing collection '{COLLECTION_NAME}'.")
                collection_ready = True

            points = []
            for chunk, vector in zip(batch, vectors):
                key_pair = (chunk["doc_name"], chunk["page_number"])
                local_idx = page_counters[key_pair]
                page_counters[key_pair] += 1
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{chunk['doc_name']}::p{chunk['page_number']}::c{local_idx}",
                    )
                )
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vector.tolist(),
                        payload=chunk,
                    )
                )

            client.upsert(collection_name=COLLECTION_NAME, points=points)
            done = min(start + BATCH_SIZE, len(chunks))
            print(f"Saved {done}/{len(chunks)} chunks to Qdrant...")

        total = client.count(collection_name=COLLECTION_NAME, exact=True).count
        print(f"\nDone! Total chunks stored in '{COLLECTION_NAME}': {total}")
    finally:
        client.close()


if __name__ == "__main__":
    build_database()
