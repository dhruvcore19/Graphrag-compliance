# Hybrid GraphRAG Evaluation Report

> **Methodology:** Ragas-formula LLM-as-judge metrics (pure-Python implementation using `openai` structured JSON via Gemini `gemini-3.5-flash-lite` + local FastEmbed `BAAI/bge-small-en-v1.5` cosine similarity). `top_k=6`, `n=12` questions.

## Overall Comparison

| Pipeline | Doc Hit | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 1.000 | 0.750 | 0.667 | 0.667 | 0.944 | 0.650 | 0.672 | 0.722 | 6.221s |
| `hybrid_rerank` | 1.000 | 0.958 | 0.917 | 0.917 | 1.000 | 0.645 | 0.553 | 0.861 | 7.504s |
| `hybrid_graphrag` | 1.000 | 0.958 | 0.917 | 1.000 | 1.000 | 0.842 | 0.541 | 0.889 | 8.655s |

## By Question Category

### Category: `direct`

| Pipeline | n | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 4 | 0.500 | 0.500 | 0.500 | 1.000 | 0.552 | 0.750 | 0.583 |
| `hybrid_rerank` | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.577 | 0.542 | 0.750 |
| `hybrid_graphrag` | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.827 | 0.551 | 1.000 |

### Category: `lexical`

| Pipeline | n | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.794 | 0.583 | 1.000 |
| `hybrid_rerank` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.788 | 0.444 | 1.000 |
| `hybrid_graphrag` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.854 | 0.409 | 1.000 |

### Category: `multi_hop`

| Pipeline | n | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_rag` | 5 | 0.800 | 0.600 | 0.600 | 0.867 | 0.642 | 0.662 | 0.667 |
| `hybrid_rerank` | 5 | 0.900 | 0.800 | 0.800 | 1.000 | 0.614 | 0.627 | 0.867 |
| `hybrid_graphrag` | 5 | 0.900 | 0.800 | 1.000 | 1.000 | 0.846 | 0.613 | 0.733 |
