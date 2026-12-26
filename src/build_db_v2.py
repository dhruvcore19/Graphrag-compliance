from pathlib import Path
import uuid

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from read_pdfs_v2 import load_chunks_v2

STORAGE_PATH = "qdrant_storage"
COLLECTION_NAME = "contracts_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
BATCH_SIZE = 64


def build_hybrid_database() -> None:
    chunks = load_chunks_v2()
    if not chunks:
        print("No chunks found. Check that your PDFs are inside data/.")
        return

    print(f"\nLoading dense model ({DENSE_MODEL})...")
    dense_model = TextEmbedding(model_name=DENSE_MODEL)

    print(f"Loading sparse BM25 model ({SPARSE_MODEL})...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    Path(STORAGE_PATH).mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=STORAGE_PATH)
    collection_ready = False

    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [c["text"] for c in batch]

            dense_vectors = list(dense_model.embed(texts))
            sparse_vectors = list(sparse_model.embed(texts))

            if not collection_ready:
                vector_size = len(dense_vectors[0])
                if not client.collection_exists(COLLECTION_NAME):
                    client.create_collection(
                        collection_name=COLLECTION_NAME,
                        vectors_config={
                            "dense": models.VectorParams(
                                size=vector_size,
                                distance=models.Distance.COSINE,
                            )
                        },
                        sparse_vectors_config={
                            "bm25": models.SparseVectorParams(
                                modifier=models.Modifier.IDF,
                            )
                        },
                    )
                    print(f"Created hybrid collection '{COLLECTION_NAME}' (dense dim={vector_size} + bm25).")
                else:
                    print(f"Using existing collection '{COLLECTION_NAME}'.")
                collection_ready = True

            points = []
            for chunk, d_vec, s_vec in zip(batch, dense_vectors, sparse_vectors):
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{chunk['doc_name']}::v2::c{chunk['chunk_id']}",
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
                        payload=chunk,
                    )
                )

            client.upsert(collection_name=COLLECTION_NAME, points=points)
            done = min(start + BATCH_SIZE, len(chunks))
            print(f"Saved {done}/{len(chunks)} chunks to '{COLLECTION_NAME}'...")

        total = client.count(collection_name=COLLECTION_NAME, exact=True).count
        print(f"\nDone! Total chunks stored in '{COLLECTION_NAME}' (dense + bm25): {total}")
    finally:
        client.close()


if __name__ == "__main__":
    build_hybrid_database()
