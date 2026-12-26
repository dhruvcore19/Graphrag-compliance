import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
import truststore

load_dotenv()

GRAPH_PATH = Path("outputs/knowledge_graph.json")
ALLOWED_LABELS = {
    "Contract",
    "Party",
    "Clause",
    "LegalConcept",
    "Requirement",
    "GoverningLaw",
}


def safe_label(raw: str) -> str:
    cleaned = raw.strip()
    return cleaned if cleaned in ALLOWED_LABELS else "Entity"


def safe_relation(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9_]+", "_", raw.upper()).strip("_")
    if not cleaned or not re.fullmatch(r"[A-Z][A-Z0-9_]*", cleaned):
        return "RELATED_TO"
    return cleaned


def load_into_neo4j() -> None:
    uri = os.getenv("NEO4J_URI", "").strip()
    username = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    database = os.getenv("NEO4J_DATABASE", "").strip() or None

    if not uri or not username or not password or "PASTE_" in uri or "PASTE_" in password:
        print("Error: Fill in NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in .env first.")
        return

    if not GRAPH_PATH.exists():
        print(f"Error: {GRAPH_PATH} not found. Run src/extract_graph.py first.")
        return

    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    print(f"Loaded {len(nodes)} nodes and {len(edges)} edges from {GRAPH_PATH}.")
    print(f"Connecting to Neo4j at {uri}...")

    truststore.inject_into_ssl()
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        driver.verify_connectivity()
        print("Connected to Neo4j successfully!")

        with driver.session(database=database) as session:
            session.run(
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            )

            for node in nodes:
                label = safe_label(node.get("label", "Entity"))
                set_label = f"n:{label}, " if label != "Entity" else ""
                query = (
                    "MERGE (n:Entity {id: $id}) "
                    f"SET {set_label}n.name = $name, "
                    "    n.entity_type = $entity_type, "
                    "    n.doc_name = $doc_name, "
                    "    n.page_number = $page_number, "
                    "    n.chunk_id = $chunk_id"
                )
                session.run(
                    query,
                    id=node["id"],
                    name=node["name"],
                    entity_type=label,
                    doc_name=node["doc_name"],
                    page_number=int(node["page_number"]),
                    chunk_id=int(node["chunk_id"]),
                )

            for edge in edges:
                rel = safe_relation(edge.get("relation", "RELATED_TO"))
                query = (
                    "MATCH (s:Entity {id: $source}) "
                    "MATCH (t:Entity {id: $target}) "
                    f"MERGE (s)-[r:{rel}]->(t) "
                    "SET r.evidence = $evidence, "
                    "    r.doc_name = $doc_name, "
                    "    r.page_number = $page_number, "
                    "    r.chunk_id = $chunk_id"
                )
                session.run(
                    query,
                    source=edge["source"],
                    target=edge["target"],
                    evidence=edge.get("evidence", ""),
                    doc_name=edge["doc_name"],
                    page_number=int(edge["page_number"]),
                    chunk_id=int(edge["chunk_id"]),
                )

            node_count = session.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
            edge_count = session.run("MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS c").single()["c"]

    print(f"\nDone! Neo4j now has {node_count} nodes and {edge_count} relationships.")


if __name__ == "__main__":
    load_into_neo4j()
