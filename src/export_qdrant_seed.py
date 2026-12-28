import gzip
import json
from pathlib import Path

from qdrant_client import QdrantClient

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_PATH = str(BASE_DIR / "qdrant_storage")
COLLECTION_NAME = "contracts_hybrid"
OUTPUT_PATH = BASE_DIR / "outputs" / "qdrant_seed.json.gz"


def export_seed() -> None:
    client = QdrantClient(path=STORAGE_PATH)
    try:
        info = client.get_collection(COLLECTION_NAME)
        params = info.config.params

        # Extract exact dense vector schema
        dense_cfg = params.vectors["dense"]
        dense_schema = {
            "name": "dense",
            "size": int(dense_cfg.size),
            "distance": dense_cfg.distance.value,
        }

        # Extract exact sparse vector schema
        sparse_cfg = params.sparse_vectors["bm25"]
        sparse_schema = {
            "name": "bm25",
            "modifier": sparse_cfg.modifier.value if sparse_cfg.modifier is not None else None,
        }

        exported_points = []
        offset = None
        while True:
            points, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=128,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for pt in points:
                payload = dict(pt.payload or {})
                if payload.get("is_uploaded") is True:
                    continue
                vecs = pt.vector or {}
                dense_vec = [round(float(x), 6) for x in vecs["dense"]]
                sparse_raw = vecs["bm25"]
                sparse_vec = {
                    "indices": [int(i) for i in sparse_raw.indices],
                    "values": [round(float(v), 6) for v in sparse_raw.values],
                }
                exported_points.append(
                    {
                        "id": str(pt.id),
                        "vector": {
                            "dense": dense_vec,
                            "bm25": sparse_vec,
                        },
                        "payload": payload,
                    }
                )
            if next_offset is None:
                break
            offset = next_offset
    finally:
        client.close()

    seed = {
        "collection": COLLECTION_NAME,
        "schema": {
            "dense": dense_schema,
            "sparse": sparse_schema,
        },
        "point_count": len(exported_points),
        "points": exported_points,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(seed, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with gzip.open(OUTPUT_PATH, "wb", compresslevel=9) as fh:
        fh.write(raw)

    size_bytes = OUTPUT_PATH.stat().st_size
    print(f"Exported {len(exported_points)} starter points to {OUTPUT_PATH}")
    print(f"Compressed size: {size_bytes / 1024:.1f} KB ({size_bytes / (1024 * 1024):.3f} MB)")
    print(f"Schema: dense={dense_schema}, sparse={sparse_schema}")


if __name__ == "__main__":
    export_seed()
