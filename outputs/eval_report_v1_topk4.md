# Hybrid GraphRAG Evaluation Report

> **Methodology:** Ragas-formula LLM-as-judge metrics (pure-Python implementation using `openai` structured JSON via Gemini `gemini-3.5-flash-lite` + local FastEmbed `BAAI/bge-small-en-v1.5` cosine similarity). `top_k=4`, `n=12` questions.

## Overall Comparison

| Pipeline | Doc Hit | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 1.000 | 0.708 | 0.583 | 0.583 | 0.958 | 0.642 | 0.681 | 0.660 | 4.649s |
| `hybrid_rerank` | 1.000 | 0.833 | 0.667 | 0.667 | 1.000 | 0.511 | 0.410 | 0.536 | 5.689s |
| `hybrid_graphrag` | 1.000 | 0.833 | 0.667 | 0.917 | 0.937 | 0.742 | 0.434 | 0.647 | 6.529s |

## By Question Category

### Category: `direct`

| Pipeline | n | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 4 | 0.500 | 0.500 | 0.500 | 1.000 | 0.587 | 0.750 | 0.583 |
| `hybrid_rerank` | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.573 | 0.542 | 0.750 |
| `hybrid_graphrag` | 4 | 1.000 | 1.000 | 1.000 | 0.833 | 0.568 | 0.600 | 1.000 |

### Category: `lexical`

| Pipeline | n | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.751 | 0.583 | 1.000 |
| `hybrid_rerank` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.505 | 0.167 | 0.667 |
| `hybrid_graphrag` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.859 | 0.192 | 0.667 |

### Category: `multi_hop`

| Pipeline | n | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 5 | 0.700 | 0.400 | 0.400 | 0.900 | 0.622 | 0.683 | 0.517 |
| `hybrid_rerank` | 5 | 0.600 | 0.200 | 0.200 | 1.000 | 0.466 | 0.450 | 0.287 |
| `hybrid_graphrag` | 5 | 0.600 | 0.200 | 0.800 | 0.982 | 0.810 | 0.447 | 0.353 |
