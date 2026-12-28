# Hybrid GraphRAG Compliance Engine

**Live Demo:** [LexGraph AI](https://lexgraphai.vercel.app/) — The public Vercel demo is read-only over the 5 pre-indexed CUAD contracts, using an in-memory Qdrant seed (`outputs/qdrant_seed.json.gz`), lazy-loaded ONNX models, and graceful fallbacks when the reranker or Neo4j AuraDB is paused. Running locally enables disk-backed Qdrant, live PDF upload and delete, and optional Neo4j graph extraction.

- **Phase 1 (Complete):** Naive Vector RAG baseline with PyMuPDF, Qdrant, FastEmbed, and Gemini.
- **Phase 2 (Complete):** Sentence-aware chunking (499 to 308 chunks), Qdrant Hybrid Dense + BM25 RRF search, and Cross-Encoder reranking with `Xenova/ms-marco-MiniLM-L-6-v2`.
- **Phase 3 (Complete):** Entity/relationship extraction with Pydantic + Gemini (49 nodes, 53 edges), Neo4j AuraDB Free loading with TLS via `truststore`, and Hybrid GraphRAG query pipeline (`src/ask_v3.py`).
- **Phase 4 (Complete):** Full-stack web application:
  - FastAPI backend (`src/api.py`) with lazy, thread-safe module-level client singletons and lightweight lifespan cleanup. REST endpoints: `GET /api/health`, `GET /api/keepalive`, `GET /api/documents`, `POST /api/upload`, `DELETE /api/documents/{doc_name}`, `GET /api/graph`, `GET /api/pdf/{doc_name}`, and `POST /api/ask`.
  - React + TypeScript + Vite + Tailwind CSS v4 frontend (`frontend/`) featuring the LexGraph AI interface, interactive 3D/2D Neo4j subgraph explorer, clickable inline page citations, Hybrid GraphRAG vs Vector-Only toggle, and embedded PDF viewer.
- **Phase 5 (Complete):** Quantitative RAG evaluation benchmark (`src/evaluate.py`, `outputs/eval_dataset.json`, `outputs/eval_report.md`) comparing `naive_rag`, `hybrid_rerank`, and `hybrid_graphrag` across deterministic retrieval metrics and Ragas-formula LLM-as-judge metrics.

## Benchmark Results (Phase 5)

### Overall Comparison (`top_k=6`, `n=12`)

| Pipeline | Doc Hit | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 1.000 | 0.750 | 0.667 | 0.667 | 0.944 | 0.650 | 0.672 | 0.722 | 6.221s |
| `hybrid_rerank` | 1.000 | 0.958 | 0.917 | 0.917 | 1.000 | 0.645 | 0.553 | 0.861 | 7.504s |
| `hybrid_graphrag` | 1.000 | 0.958 | 0.917 | **1.000** | **1.000** | **0.842** | 0.541 | **0.889** | 8.655s |

### Category Highlights

- **`direct` (`n=4`):** `naive_rag` missed gold pages on 2/4 queries (Page Recall `0.500`, Context Recall `0.583`). Both `hybrid_rerank` and `hybrid_graphrag` achieved `1.000` Page Recall & Full Page Coverage, with `hybrid_graphrag` reaching **`1.000` Context Recall**, **`1.000` Faithfulness**, and **`0.827` Answer Relevancy** (vs `0.552` `naive_rag` / `0.577` `hybrid_rerank`).
- **`lexical` (`n=3`):** All three pipelines achieved `1.000` Page Recall, Full Page Coverage, Faithfulness, and Context Recall; `hybrid_graphrag` led on **Answer Relevancy (`0.854`** vs `0.794` `naive_rag` / `0.788` `hybrid_rerank`).
- **`multi_hop` (`n=5`):** `hybrid_graphrag` reached **`1.000` Graph Page Coverage** (vs `0.600` `naive_rag` / `0.800` `hybrid_rerank`), **`1.000` Faithfulness** (vs `0.867` `naive_rag`), and **`0.846` Answer Relevancy** (vs `0.642` `naive_rag` / `0.614` `hybrid_rerank`).

### Eval-Driven Iteration (`v1 → v2`)

Diagnostic review of the `v1` baseline (`top_k=4`, raw cross-encoder sorting) revealed that MS-MARCO over-rewarded page-1 cover/exhibit header chunks when questions named exact agreements, and the prompt did not treat Neo4j evidence snippets as primary citable context. Upgrading both `src/api.py` and `src/evaluate.py` to `top_k=6`, rank-blended RRF between hybrid RRF rank and cross-encoder rank (`1 / (20 + rrf_rank) + 1 / (20 + ce_rank)`), and GraphRAG prompt alignment lifted every metric for `hybrid_graphrag`:

| `hybrid_graphrag` Metric | `v1` (`top_k=4`, raw CE) | `v2` (`top_k=6`, rank-blended CE + graph prompt) | Delta |
|---|---:|---:|---:|
| Page Recall | 0.833 | 0.958 | **+0.125** |
| Full Page Coverage | 0.667 | 0.917 | **+0.250** |
| Graph Page Coverage | 0.917 | 1.000 | **+0.083** |
| Faithfulness | 0.937 | 1.000 | **+0.063** |
| Answer Relevancy | 0.742 | 0.842 | **+0.100** |
| Context Precision | 0.434 | 0.541 | **+0.107** |
| Context Recall | 0.647 | 0.889 | **+0.242** |
| Avg Latency | 6.529s | 8.655s | +2.126s |

*(Archived baseline artifacts: `outputs/eval_report_v1_topk4.md` and `outputs/eval_results_v1_topk4.json`.)*

### Methodology & Trade-Offs

- **Golden Dataset:** Verbatim-verified 12-question evaluation set (`outputs/eval_dataset.json`: 4 `direct`, 3 `lexical`, 5 `multi_hop`) covering all 5 CUAD affiliate agreement PDFs, with every `reference_contexts` quote verified against PyMuPDF page text and every `multi_hop` edge verified against `outputs/knowledge_graph.json`.
- **Scoring:** Pure-Python Ragas-formula LLM-as-judge metrics (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`) via Gemini `gemini-3.5-flash-lite` (OpenAI-compatible structured JSON endpoint) and local FastEmbed `BAAI/bge-small-en-v1.5` cosine similarity. *(Pure-Python implementation avoids `pyarrow` native DLL blocking under Windows Application Control.)*
- **Known Trade-Offs:** Same-model generator/judge usage (`gemini-3.5-flash-lite`) may introduce mild self-preference bias; `hybrid_graphrag` adds **`+2.43s`** average latency over `naive_rag` (`8.655s` vs `6.221s`) and trades some **Context Precision** (`0.541` vs `0.672` `naive_rag`) for substantially higher Page Recall (`0.958`), Graph Page Coverage (`1.000`), Faithfulness (`1.000`), Context Recall (`0.889`), and Answer Relevancy (`0.842`).

### Reproduce the Benchmark

```powershell
.\venv\Scripts\python.exe src/evaluate.py
```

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
