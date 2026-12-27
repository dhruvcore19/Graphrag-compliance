# Hybrid GraphRAG Compliance Engine

- **Phase 1 (Complete):** Naive Vector RAG baseline with PyMuPDF, Qdrant, FastEmbed, and Gemini.
- **Phase 2 (Complete):** Sentence-aware chunking (499 to 308 chunks), Qdrant Hybrid Dense + BM25 RRF search, and Cross-Encoder reranking with `Xenova/ms-marco-MiniLM-L-6-v2`.
- **Phase 3 (Complete):** Entity/relationship extraction with Pydantic + Gemini (49 nodes, 53 edges), Neo4j AuraDB Free loading with TLS via `truststore`, and Hybrid GraphRAG query pipeline (`src/ask_v3.py`).
- **Phase 4 (Complete):** Full-stack web application:
  - FastAPI backend (`src/api.py`) with lifespan-cached Qdrant, FastEmbed, Cross-Encoder, Neo4j, and Gemini clients plus REST endpoints (`/api/health`, `/api/documents`, `/api/graph`, `/api/pdf/{doc_name}`, `/api/ask`).
  - React + TypeScript + Vite + Tailwind CSS v4 frontend (`frontend/`) featuring the LexGraph AI interface, interactive 3D/2D Neo4j subgraph explorer, clickable inline page citations, Hybrid GraphRAG vs Vector-Only toggle, and embedded PDF viewer.
- **Phase 5 (Next):** Quantitative RAG evaluation benchmark.

## Quickstart

### 1. Start the FastAPI backend
```powershell
.\venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### 2. Start the Vite frontend
```powershell
cd frontend
npm run dev -- --port 5173
```

Then open `http://localhost:5173` in your browser (Vite proxies `/api` requests to `http://127.0.0.1:8000`).
