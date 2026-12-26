# Hybrid GraphRAG Compliance Engine

- **Phase 1 (Complete):** Naive Vector RAG baseline with PyMuPDF, Qdrant, FastEmbed, and Gemini.
- **Phase 2 (Complete):** Sentence-aware chunking (499 to 308 chunks), Qdrant Hybrid Dense + BM25 RRF search, and Cross-Encoder reranking with `Xenova/ms-marco-MiniLM-L-6-v2`.
- **Phase 3 (Complete):** Entity/relationship extraction with Pydantic + Gemini (49 nodes, 53 edges), Neo4j AuraDB Free loading with TLS via `truststore`, and Hybrid GraphRAG query pipeline (`src/ask_v3.py`).
- **Phases 4–5:** In progress (web app and RAGAS evaluation).
