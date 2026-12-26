import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

from read_pdfs_v2 import load_chunks_v2

load_dotenv()

OUTPUT_PATH = Path("outputs/knowledge_graph.json")
KEYWORDS = (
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


class GraphNode(BaseModel):
    id: str = Field(description="Short canonical snake_case ID")
    label: str = Field(description="Contract, Party, Clause, LegalConcept, Requirement, or GoverningLaw")
    name: str = Field(description="Readable name")
    doc_name: str
    page_number: int
    chunk_id: int


class GraphEdge(BaseModel):
    source: str = Field(description="Source node id")
    target: str = Field(description="Target node id")
    relation: str = Field(description="UPPER_SNAKE_CASE relation type")
    evidence: str = Field(description="Short supporting phrase under 140 chars")
    doc_name: str
    page_number: int
    chunk_id: int


class ExtractionResult(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


def normalize_id(raw: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")


def normalize_relation(raw: str) -> str:
    return re.sub(r"[^A-Z0-9_]+", "_", raw.upper()).strip("_") or "RELATED_TO"


def keyword_score(text: str) -> int:
    lowered = text.lower()
    return sum(1 for kw in KEYWORDS if kw in lowered)


def select_chunks(chunks: list[dict], per_doc: int, run_all: bool) -> list[dict]:
    if run_all:
        return chunks

    by_doc: dict[str, list[dict]] = defaultdict(list)
    for ch in chunks:
        by_doc[ch["doc_name"]].append(ch)

    selected: list[dict] = []
    for doc_name in sorted(by_doc):
        ranked = sorted(
            by_doc[doc_name],
            key=lambda c: (-keyword_score(c["text"]), c["chunk_id"]),
        )
        selected.extend(ranked[:per_doc])
    return selected


def parse_json_payload(raw_text: str) -> ExtractionResult:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model response did not contain a JSON object.")

    return ExtractionResult.model_validate_json(cleaned[start : end + 1])


def extract_batch(client: genai.Client, model_name: str, batch: list[dict]) -> ExtractionResult:
    blocks = []
    for ch in batch:
        blocks.append(
            f"[doc_name={ch['doc_name']} | page_number={ch['page_number']} | chunk_id={ch['chunk_id']}]\n"
            f"{ch['text']}"
        )

    prompt = (
        "You are a legal knowledge-graph extractor.\n"
        "Extract ONLY facts explicitly stated in the contract excerpts below.\n"
        "Return ONLY valid JSON matching this exact schema (no prose, no markdown):\n"
        '{\n'
        '  "nodes": [{"id": "snake_case_id", "label": "Contract|Party|Clause|LegalConcept|Requirement|GoverningLaw", "name": "Readable Name", "doc_name": "exact_filename.pdf", "page_number": 1, "chunk_id": 0}],\n'
        '  "edges": [{"source": "node_id", "target": "node_id", "relation": "UPPER_SNAKE_CASE", "evidence": "short phrase under 140 chars", "doc_name": "exact_filename.pdf", "page_number": 1, "chunk_id": 0}]\n'
        '}\n'
        "Guidelines:\n"
        "- Include 1 Contract node per document using a short unique id (e.g., cybergy_agreement).\n"
        "- Reuse identical node ids when the same clause, party, or concept appears multiple times.\n"
        "- Prefer concrete relations like HAS_CLAUSE, REFERENCES, REQUIRES_NOTICE, TERMINATED_FOR, RENEWAL_TERM, GOVERNED_BY, OBLIGATES, EXEMPTS, APPLIES_TO.\n"
        "- Every edge source and target MUST match a node id in your nodes list.\n"
        "- Keep doc_name, page_number, and chunk_id exact from the excerpt header.\n"
        "- Aim for 8 to 18 high-value nodes and 8 to 20 edges per batch.\n\n"
        "Excerpts:\n"
        + "\n\n---\n\n".join(blocks)
    )

    last_error = None
    for attempt in range(1, 3):
        try:
            interaction = client.interactions.create(model=model_name, input=prompt)
            text = (interaction.output_text or "").strip()
            return parse_json_payload(text)
        except Exception as exc:
            last_error = exc
            msg = str(exc)
            if attempt == 1 and ("503" in msg or "429" in msg or "JSON" in msg):
                print(f"  Temporary issue ({type(exc).__name__}), retrying in 5s...")
                time.sleep(5)
                continue
            raise last_error

    raise last_error  # pragma: no cover


def build_graph(per_doc: int = 6, batch_size: int = 6, run_all: bool = False) -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        print("Error: GEMINI_API_KEY is missing in .env.")
        return

    all_chunks = load_chunks_v2()
    if not all_chunks:
        print("No chunks found.")
        return

    chosen = select_chunks(all_chunks, per_doc=per_doc, run_all=run_all)
    print(f"\nSelected {len(chosen)} high-signal chunks across your contracts.")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for ch in chosen:
        grouped[ch["doc_name"]].append(ch)

    batches: list[tuple[str, list[dict]]] = []
    for doc_name in sorted(grouped):
        doc_chunks = grouped[doc_name]
        for start in range(0, len(doc_chunks), batch_size):
            batches.append((doc_name, doc_chunks[start : start + batch_size]))

    client = genai.Client(api_key=api_key)
    node_map: dict[str, dict] = {}
    edge_seen: set[tuple[str, str, str]] = set()
    edges: list[dict] = []

    print(f"Running {len(batches)} extraction batch(es) with {model_name}...\n")
    for idx, (doc_name, batch) in enumerate(batches, start=1):
        pages = sorted({ch["page_number"] for ch in batch})
        print(f"Batch {idx}/{len(batches)}: {doc_name} (Pages {pages})")
        try:
            result = extract_batch(client, model_name, batch)
        except Exception as exc:
            print(f"  Skipped batch due to error: {exc}")
            continue

        batch_nodes = 0
        for node in result.nodes:
            nid = normalize_id(node.id)
            if not nid or nid in node_map:
                continue
            node_map[nid] = {
                "id": nid,
                "label": node.label.strip(),
                "name": node.name.strip(),
                "doc_name": node.doc_name,
                "page_number": node.page_number,
                "chunk_id": node.chunk_id,
            }
            batch_nodes += 1

        batch_edges = 0
        for edge in result.edges:
            src = normalize_id(edge.source)
            tgt = normalize_id(edge.target)
            rel = normalize_relation(edge.relation)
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
                    "doc_name": edge.doc_name,
                    "page_number": edge.page_number,
                    "chunk_id": edge.chunk_id,
                }
            )
            batch_edges += 1

        print(f"  +{batch_nodes} new nodes, +{batch_edges} new edges")
        if idx < len(batches):
            time.sleep(1.5)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    graph = {"nodes": list(node_map.values()), "edges": edges}
    OUTPUT_PATH.write_text(json.dumps(graph, indent=2), encoding="utf-8")

    print(f"\nSaved knowledge graph to {OUTPUT_PATH}")
    print(f"Total unique nodes: {len(graph['nodes'])}")
    print(f"Total valid edges : {len(graph['edges'])}")

    if graph["edges"]:
        print("\n=== Sample Extracted Relationships ===")
        for edge in graph["edges"][:8]:
            print(
                f"  ({edge['source']}) -[{edge['relation']}]-> ({edge['target']}) "
                f"[p.{edge['page_number']}]"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract a contract knowledge graph to JSON.")
    parser.add_argument("--per-doc", type=int, default=6, help="Top chunks per PDF to extract.")
    parser.add_argument("--batch-size", type=int, default=6, help="Chunks per Gemini API call.")
    parser.add_argument("--all", action="store_true", help="Extract from all chunks.")
    args = parser.parse_args()
    build_graph(per_doc=args.per_doc, batch_size=args.batch_size, run_all=args.all)
