import argparse
import json
import math
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import truststore
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from google import genai
from neo4j import GraphDatabase
from openai import OpenAI
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

STORAGE_PATH = str(BASE_DIR / "qdrant_storage")
COLLECTION_NAME = "contracts_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

DATASET_PATH = BASE_DIR / "outputs" / "eval_dataset.json"
PREDICTIONS_PATH = BASE_DIR / "outputs" / "eval_predictions.json"
SCORES_PATH = BASE_DIR / "outputs" / "eval_scores.json"
RESULTS_PATH = BASE_DIR / "outputs" / "eval_results.json"
REPORT_PATH = BASE_DIR / "outputs" / "eval_report.md"

PIPELINES = ["naive_rag", "hybrid_rerank", "hybrid_graphrag"]
CATEGORIES = ["direct", "lexical", "multi_hop"]
TOP_K = 6
CANDIDATE_K = 15

STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "when",
    "where", "which", "who", "how", "why", "can", "could", "would", "should",
    "are", "was", "were", "have", "has", "had", "does", "did", "not", "but",
    "into", "onto", "about", "under", "between", "these", "those", "their",
    "there", "they", "them", "than", "then", "also", "only", "other", "been",
    "any", "all", "related", "linked", "agreement", "agreements", "contract",
    "contracts", "clause", "clauses", "section", "sections", "tell", "explain",
    "list", "give", "show",
}


# ---------------------------------------------------------------------------
# Flat Pydantic schemas for Ragas-formula LLM-as-judge (all fields required)
# ---------------------------------------------------------------------------

class ClaimsOutput(BaseModel):
    claims: list[str]


class ClaimVerdictItem(BaseModel):
    claim: str
    supported: bool
    reason: str


class FaithfulnessVerdictsOutput(BaseModel):
    verdicts: list[ClaimVerdictItem]


class ReverseQuestionsOutput(BaseModel):
    questions: list[str]
    noncommittal: bool
    reason: str


class ContextRelevanceOutput(BaseModel):
    relevant: bool
    reason: str


class RecallVerdictItem(BaseModel):
    statement: str
    attributed: bool
    reason: str


class ContextRecallOutput(BaseModel):
    verdicts: list[RecallVerdictItem]


# ---------------------------------------------------------------------------
# Shared helpers matching src/api.py and src/ask_v3.py
# ---------------------------------------------------------------------------

def extract_keywords(question: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z]{3,}", question.lower())
    keywords: list[str] = []
    for tok in tokens:
        if tok in STOP_WORDS:
            continue
        stem = tok
        if len(stem) > 5 and stem.endswith("ies"):
            stem = stem[:-3] + "y"
        else:
            for suffix in ("ation", "ition", "ment", "ness", "ing", "ed", "es", "s"):
                if stem.endswith(suffix) and len(stem) - len(suffix) >= 5:
                    stem = stem[: -len(suffix)]
                    break
        if stem not in STOP_WORDS and stem not in keywords:
            keywords.append(stem)
    return keywords[:8]


def _neo4j_configured() -> bool:
    uri = os.getenv("NEO4J_URI", "").strip()
    username = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    return bool(
        uri and username and password and "PASTE_" not in uri and "PASTE_" not in password
    )


def _gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "PASTE_YOUR_KEY_HERE":
        raise RuntimeError("GEMINI_API_KEY is missing in .env.")
    return key


def format_chunk_context(ch: dict[str, Any], rank: int) -> str:
    return (
        f"[Text Source {rank}] File: {ch['doc_name']} | Page: {ch['page_number']}\n"
        f"{ch['text']}"
    )


def format_graph_fact_line(f: dict[str, Any]) -> str:
    line = (
        f"({f['source_name']}) -[{f['relation']}]-> ({f['target_name']}) "
        f"[{f['doc_name']}, Page {f['page_number']}]"
    )
    if f.get("evidence"):
        line += f" | Evidence: {f['evidence']}"
    return line


def build_generation_prompt(
    question: str,
    chunks: list[dict[str, Any]],
    graph_facts: list[dict[str, Any]],
    use_graph: bool,
) -> str:
    context_blocks = [
        format_chunk_context(ch, idx) for idx, ch in enumerate(chunks, start=1)
    ]
    if use_graph and graph_facts:
        graph_section = "\n".join(format_graph_fact_line(f) for f in graph_facts)
        mode_instruction = (
            "Answer using BOTH the text excerpts AND the Neo4j Knowledge Graph Facts below.\n"
            "2. Treat the Neo4j Knowledge Graph Facts (including their verbatim evidence snippets and [doc_name, Page X] provenance) as verified primary evidence extracted directly from the contracts.\n"
            "3. Explicitly connect related clauses/criteria surfaced by the Knowledge Graph, and do NOT claim information is missing or cut off if it appears in the Neo4j Knowledge Graph Facts.\n"
        )
    else:
        graph_section = "Graph retrieval disabled or no linked graph facts found."
        mode_instruction = (
            "Answer ONLY using the text excerpts below.\n"
            "2. Only cite relationships explicitly stated in the text excerpts.\n"
        )
    return (
        "You are a precise legal compliance assistant powered by Hybrid GraphRAG.\n"
        + mode_instruction
        + "Rules:\n"
        "1. Cite every factual claim inline as [doc_name, Page X].\n"
        "3. Do not guess or invent missing details.\n"
        "4. If evidence is missing or cut off, state that clearly.\n\n"
        "Text Excerpts:\n"
        + "\n\n---\n\n".join(context_blocks)
        + "\n\nKnowledge Graph Relationships:\n"
        + graph_section
        + f"\n\nQuestion: {question}\n\nGrounded Answer:"
    )


def compute_deterministic_metrics(
    expected_doc: str,
    expected_pages: list[int],
    chunks: list[dict[str, Any]],
    graph_facts: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    chunk_docs = {ch["doc_name"] for ch in chunks}
    doc_hit = 1.0 if expected_doc in chunk_docs else 0.0

    chunk_pages = {
        int(ch["page_number"]) for ch in chunks if ch["doc_name"] == expected_doc
    }
    exp_set = {int(p) for p in expected_pages}
    matched_pages = chunk_pages & exp_set
    page_recall = len(matched_pages) / len(exp_set) if exp_set else 0.0
    full_page_coverage = 1.0 if exp_set and exp_set.issubset(chunk_pages) else 0.0

    metrics = {
        "doc_hit_rate": round(doc_hit, 4),
        "page_recall": round(page_recall, 4),
        "full_page_coverage": round(full_page_coverage, 4),
    }

    if graph_facts is not None:
        graph_pages = {
            int(f["page_number"]) for f in graph_facts if f.get("doc_name") == expected_doc
        }
        union_pages = chunk_pages | graph_pages
        metrics["graph_page_coverage"] = round(
            1.0 if exp_set and exp_set.issubset(union_pages) else 0.0, 4
        )
    else:
        metrics["graph_page_coverage"] = metrics["full_page_coverage"]

    return metrics


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


# ---------------------------------------------------------------------------
# Stage A: Retrieval + Generation (3 Pipelines)
# ---------------------------------------------------------------------------

class EvalRunner:
    def __init__(self) -> None:
        truststore.inject_into_ssl()
        self.model_name = (
            os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
            or "gemini-3.5-flash-lite"
        )
        print(f"Loading models (dense={DENSE_MODEL}, sparse={SPARSE_MODEL}, rerank={RERANK_MODEL})...")
        self.dense_model = TextEmbedding(model_name=DENSE_MODEL)
        self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
        self.reranker = TextCrossEncoder(model_name=RERANK_MODEL)
        self.qdrant = QdrantClient(path=STORAGE_PATH)
        self.genai_client = genai.Client(api_key=_gemini_key())

        self.neo4j_driver = None
        self.neo4j_database = os.getenv("NEO4J_DATABASE", "").strip() or None
        if _neo4j_configured():
            driver = GraphDatabase.driver(
                os.getenv("NEO4J_URI", "").strip(),
                auth=(
                    os.getenv("NEO4J_USERNAME", "").strip(),
                    os.getenv("NEO4J_PASSWORD", "").strip(),
                ),
            )
            driver.verify_connectivity()
            self.neo4j_driver = driver
            print("Connected to Neo4j AuraDB.")
        else:
            print("Warning: Neo4j not configured; hybrid_graphrag will return 0 graph facts.")

    def close(self) -> None:
        self.qdrant.close()
        if self.neo4j_driver is not None:
            self.neo4j_driver.close()

    def retrieve_dense_only(self, question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        dense_query = next(self.dense_model.query_embed(question)).tolist()
        response = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=dense_query,
            using="dense",
            limit=top_k,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            results.append(
                {
                    "rank": rank,
                    "rrf_rank": rank,
                    "rerank_score": float(point.score or 0.0),
                    "doc_name": payload.get("doc_name", "unknown"),
                    "page_number": int(payload.get("page_number", 0)),
                    "text": payload.get("text", ""),
                }
            )
        return results

    def retrieve_hybrid_rerank(self, question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        dense_query = next(self.dense_model.query_embed(question)).tolist()
        sparse_raw = next(self.sparse_model.query_embed(question))
        sparse_query = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )
        response = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=dense_query, using="dense", limit=CANDIDATE_K),
                models.Prefetch(query=sparse_query, using="bm25", limit=CANDIDATE_K),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=CANDIDATE_K,
            with_payload=True,
        )
        candidates: list[dict[str, Any]] = []
        for rrf_rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            candidates.append(
                {
                    "rrf_rank": rrf_rank,
                    "doc_name": payload.get("doc_name", "unknown"),
                    "page_number": int(payload.get("page_number", 0)),
                    "text": payload.get("text", ""),
                }
            )
        if not candidates:
            return []
        scores = list(self.reranker.rerank(question, [c["text"] for c in candidates]))
        for cand, score in zip(candidates, scores):
            cand["rerank_score"] = float(score)

        # Rank-blended RRF between initial hybrid RRF rank and cross-encoder rank
        by_ce = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        for ce_rank, cand in enumerate(by_ce, start=1):
            cand["fused_score"] = (1.0 / (20 + cand["rrf_rank"])) + (1.0 / (20 + ce_rank))

        candidates.sort(key=lambda x: (x["fused_score"], x["rerank_score"]), reverse=True)
        top_chunks = candidates[:top_k]
        for rank, item in enumerate(top_chunks, start=1):
            item["rank"] = rank
        return top_chunks

    def fetch_graph_facts(
        self,
        question: str,
        chunks: list[dict[str, Any]],
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        if self.neo4j_driver is None:
            return []
        seen_pairs = set()
        doc_pages = []
        for ch in chunks:
            pair = (ch["doc_name"], ch["page_number"])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                doc_pages.append({"doc_name": pair[0], "page_number": pair[1]})

        keywords = extract_keywords(question)
        cypher = """
        MATCH (seed:Entity)
        WHERE (
          any(pair IN $doc_pages WHERE seed.doc_name = pair.doc_name AND seed.page_number = pair.page_number)
          OR any(kw IN $keywords WHERE toLower(seed.name) CONTAINS kw OR toLower(seed.id) CONTAINS kw)
        )
        WITH DISTINCT seed
        MATCH path = (seed)-[*1..2]-(:Entity)
        UNWIND relationships(path) AS rel
        WITH DISTINCT rel,
             CASE
               WHEN any(kw IN $keywords WHERE
                 toLower(startNode(rel).name) CONTAINS kw
                 OR toLower(endNode(rel).name) CONTAINS kw
                 OR toLower(type(rel)) CONTAINS kw
                 OR toLower(coalesce(rel.evidence, '')) CONTAINS kw) THEN 2
               WHEN any(pair IN $doc_pages WHERE
                 rel.doc_name = pair.doc_name AND rel.page_number = pair.page_number) THEN 1
               ELSE 0
             END AS relevance
        ORDER BY relevance DESC, rel.doc_name, rel.page_number
        LIMIT $limit
        RETURN
          startNode(rel).name AS source_name,
          type(rel) AS relation,
          endNode(rel).name AS target_name,
          coalesce(rel.evidence, '') AS evidence,
          coalesce(rel.doc_name, 'unknown') AS doc_name,
          coalesce(rel.page_number, 0) AS page_number
        """
        with self.neo4j_driver.session(database=self.neo4j_database) as session:
            result = session.run(cypher, doc_pages=doc_pages, keywords=keywords, limit=limit)
            return [dict(record) for record in result]

    def generate_answer(self, prompt: str, max_retries: int = 4) -> str:
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                interaction = self.genai_client.interactions.create(
                    model=self.model_name,
                    input=prompt,
                )
                return (interaction.output_text or "").strip()
            except Exception as exc:
                last_err = exc
                wait = min(30.0, (2 ** attempt) * 1.5)
                print(f"  [gen retry {attempt + 1}/{max_retries}] {exc} -> sleep {wait:.1f}s")
                time.sleep(wait)
        raise RuntimeError(f"Gemini generation failed after {max_retries} attempts: {last_err}")

    def run_pipeline(self, pipeline: str, item: dict[str, Any]) -> dict[str, Any]:
        question = item["question"]
        t0 = time.perf_counter()

        if pipeline == "naive_rag":
            chunks = self.retrieve_dense_only(question, top_k=TOP_K)
            graph_facts: list[dict[str, Any]] = []
            use_graph = False
        elif pipeline == "hybrid_rerank":
            chunks = self.retrieve_hybrid_rerank(question, top_k=TOP_K)
            graph_facts = []
            use_graph = False
        elif pipeline == "hybrid_graphrag":
            chunks = self.retrieve_hybrid_rerank(question, top_k=TOP_K)
            graph_facts = self.fetch_graph_facts(question, chunks, limit=20)
            use_graph = True
        else:
            raise ValueError(f"Unknown pipeline: {pipeline}")

        prompt = build_generation_prompt(question, chunks, graph_facts, use_graph=use_graph)
        answer = self.generate_answer(prompt)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        retrieved_contexts = [
            format_chunk_context(ch, idx) for idx, ch in enumerate(chunks, start=1)
        ]
        if pipeline == "hybrid_graphrag" and graph_facts:
            graph_block = "Neo4j Knowledge Graph Facts:\n" + "\n".join(
                f"- {format_graph_fact_line(f)}" for f in graph_facts
            )
            retrieved_contexts.append(graph_block)

        det_metrics = compute_deterministic_metrics(
            expected_doc=item["expected_doc"],
            expected_pages=item["expected_pages"],
            chunks=chunks,
            graph_facts=graph_facts if pipeline == "hybrid_graphrag" else None,
        )

        return {
            "id": item["id"],
            "category": item["category"],
            "pipeline": pipeline,
            "question": question,
            "reference": item["reference"],
            "expected_doc": item["expected_doc"],
            "expected_pages": item["expected_pages"],
            "answer": answer,
            "chunks": chunks,
            "graph_facts": graph_facts,
            "retrieved_contexts": retrieved_contexts,
            "latency_ms": latency_ms,
            "model": self.model_name,
            "deterministic_metrics": det_metrics,
        }


# ---------------------------------------------------------------------------
# Stage B: Pure-Python Ragas-Formula LLM-as-Judge
# ---------------------------------------------------------------------------

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class RagasFormulaJudge:
    def __init__(self, dense_model: TextEmbedding, judge_model: str) -> None:
        self.dense_model = dense_model
        self.judge_model = judge_model
        self.client = OpenAI(
            api_key=_gemini_key(),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    def _call_structured(
        self,
        schema: type[BaseModel],
        system_prompt: str,
        user_prompt: str,
        max_retries: int = 7,
    ) -> BaseModel:
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt}\n"
            f"Return ONLY valid JSON matching this JSON schema exactly:\n{schema_hint}"
        )
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.judge_model,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": full_system},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                raw = (resp.choices[0].message.content or "").strip()
                # Strip markdown fences if model wraps JSON
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
                return schema.model_validate_json(raw)
            except Exception as exc:
                last_err = exc
                is_rate_limit = "429" in str(exc) or "rate" in str(exc).lower()
                wait = min(65.0, (2 ** attempt) * (3.0 if is_rate_limit else 1.5))
                print(f"  [judge retry {attempt + 1}/{max_retries}] {exc} -> sleep {wait:.1f}s")
                time.sleep(wait)
        raise RuntimeError(f"Judge call failed for {schema.__name__}: {last_err}")

    def score_faithfulness(self, answer: str, contexts: list[str]) -> dict[str, Any]:
        # Step 1: Decompose answer into atomic factual claims
        claims_out: ClaimsOutput = self._call_structured(
            ClaimsOutput,
            "Extract every distinct, atomic factual claim stated in the assistant's answer. "
            "Do not include meta-commentary or inline bracket citations as separate claims. "
            "If the answer only states that no evidence was found / refuses to answer, return an empty list.",
            f"Answer:\n{answer}",
        )  # type: ignore[assignment]

        claims = [c.strip() for c in claims_out.claims if c.strip()]
        if not claims:
            return {
                "score": 1.0,
                "claim_count": 0,
                "supported_count": 0,
                "verdicts": [],
            }

        joined_ctx = "\n\n---\n\n".join(contexts)
        verdicts_out: FaithfulnessVerdictsOutput = self._call_structured(
            FaithfulnessVerdictsOutput,
            "Judge strictly whether each factual claim can be directly inferred from the given Contexts. "
            "Set supported=true ONLY if explicitly supported by the Contexts; otherwise supported=false. "
            "Return one verdict per claim in the exact same order.",
            f"Contexts:\n{joined_ctx}\n\nClaims:\n" + json.dumps(claims, ensure_ascii=False),
        )  # type: ignore[assignment]

        verdicts = verdicts_out.verdicts
        total = len(verdicts) if verdicts else len(claims)
        supported = sum(1 for v in verdicts if v.supported)
        score = supported / total if total > 0 else 1.0
        return {
            "score": round(float(score), 4),
            "claim_count": total,
            "supported_count": supported,
            "verdicts": [v.model_dump() for v in verdicts],
        }

    def score_answer_relevancy(self, question: str, answer: str) -> dict[str, Any]:
        rq_out: ReverseQuestionsOutput = self._call_structured(
            ReverseQuestionsOutput,
            "Given an answer, generate exactly 3 DISTINCT, specific questions that this answer directly responds to. "
            "Set noncommittal=true if the answer refuses, says 'I don't know', says evidence is missing without answering, or is evasive. "
            "Otherwise set noncommittal=false.",
            f"Answer:\n{answer}",
        )  # type: ignore[assignment]

        gen_qs = [q.strip() for q in rq_out.questions if q.strip()][:3]
        if rq_out.noncommittal or not gen_qs:
            return {
                "score": 0.0,
                "noncommittal": bool(rq_out.noncommittal),
                "generated_questions": gen_qs,
                "similarities": [],
                "reason": rq_out.reason,
            }

        q_vec = next(self.dense_model.query_embed(question))
        g_vecs = list(self.dense_model.embed(gen_qs))
        sims = [cosine_sim(q_vec, gv) for gv in g_vecs]
        score = float(np.mean(sims)) if sims else 0.0
        score = max(0.0, min(1.0, score))
        return {
            "score": round(score, 4),
            "noncommittal": False,
            "generated_questions": gen_qs,
            "similarities": [round(s, 4) for s in sims],
            "reason": rq_out.reason,
        }

    def score_context_precision(
        self,
        question: str,
        reference: str,
        contexts: list[str],
    ) -> dict[str, Any]:
        v_list: list[int] = []
        reasons: list[str] = []
        for idx, ctx in enumerate(contexts, start=1):
            rel_out: ContextRelevanceOutput = self._call_structured(
                ContextRelevanceOutput,
                "Determine whether the given Context chunk is useful/relevant for producing the Reference answer to the Question. "
                "Set relevant=true if it contains information directly supporting any part of the Reference answer, else false.",
                f"Question: {question}\n\nReference Answer: {reference}\n\nContext [{idx}]:\n{ctx}",
            )  # type: ignore[assignment]
            v_list.append(1 if rel_out.relevant else 0)
            reasons.append(rel_out.reason)

        total_rel = sum(v_list)
        if total_rel == 0:
            ap = 0.0
        else:
            running_hits = 0
            prec_sum = 0.0
            for k, v_k in enumerate(v_list, start=1):
                if v_k == 1:
                    running_hits += 1
                    prec_sum += running_hits / k
            ap = prec_sum / total_rel

        return {
            "score": round(float(ap), 4),
            "relevance_vector": v_list,
            "reasons": reasons,
        }

    def score_context_recall(
        self,
        question: str,
        reference: str,
        contexts: list[str],
    ) -> dict[str, Any]:
        joined_ctx = "\n\n---\n\n".join(contexts)
        rec_out: ContextRecallOutput = self._call_structured(
            ContextRecallOutput,
            "Decompose the Reference Answer into atomic factual statements. "
            "For each statement, judge strictly whether it can be attributed to / supported by the given Contexts. "
            "Set attributed=true if supported by the Contexts, otherwise false.",
            f"Question: {question}\n\nReference Answer:\n{reference}\n\nContexts:\n{joined_ctx}",
        )  # type: ignore[assignment]

        verdicts = rec_out.verdicts
        total = len(verdicts)
        attributed = sum(1 for v in verdicts if v.attributed)
        score = attributed / total if total > 0 else 0.0
        return {
            "score": round(float(score), 4),
            "statement_count": total,
            "attributed_count": attributed,
            "verdicts": [v.model_dump() for v in verdicts],
        }

    def score_prediction(self, pred: dict[str, Any], pace_s: float = 2.0) -> dict[str, Any]:
        q = pred["question"]
        ans = pred["answer"]
        ref = pred["reference"]
        ctxs = pred["retrieved_contexts"]

        f_res = self.score_faithfulness(ans, ctxs)
        time.sleep(pace_s)
        ar_res = self.score_answer_relevancy(q, ans)
        time.sleep(pace_s)
        cp_res = self.score_context_precision(q, ref, ctxs)
        time.sleep(pace_s)
        cr_res = self.score_context_recall(q, ref, ctxs)

        return {
            "id": pred["id"],
            "category": pred["category"],
            "pipeline": pred["pipeline"],
            "judge_model": self.judge_model,
            "faithfulness": f_res["score"],
            "answer_relevancy": ar_res["score"],
            "context_precision": cp_res["score"],
            "context_recall": cr_res["score"],
            "details": {
                "faithfulness": f_res,
                "answer_relevancy": ar_res,
                "context_precision": cp_res,
                "context_recall": cr_res,
            },
        }


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report
# ---------------------------------------------------------------------------

def _mean_safe(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return None
    return round(float(np.mean(clean)), 4)


def aggregate_results(
    predictions: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    judge_model: str,
) -> dict[str, Any]:
    score_map = {(s["pipeline"], s["id"]): s for s in scores}
    rows: list[dict[str, Any]] = []
    for p in predictions:
        key = (p["pipeline"], p["id"])
        s = score_map.get(key, {})
        dm = p["deterministic_metrics"]
        rows.append(
            {
                "id": p["id"],
                "category": p["category"],
                "pipeline": p["pipeline"],
                "latency_s": round(p["latency_ms"] / 1000.0, 3),
                "doc_hit_rate": dm["doc_hit_rate"],
                "page_recall": dm["page_recall"],
                "full_page_coverage": dm["full_page_coverage"],
                "graph_page_coverage": dm["graph_page_coverage"],
                "faithfulness": s.get("faithfulness"),
                "answer_relevancy": s.get("answer_relevancy"),
                "context_precision": s.get("context_precision"),
                "context_recall": s.get("context_recall"),
            }
        )

    def summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        metric_keys = [
            "doc_hit_rate",
            "page_recall",
            "full_page_coverage",
            "graph_page_coverage",
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "latency_s",
        ]
        out: dict[str, Any] = {"n": len(subset)}
        for k in metric_keys:
            out[k] = _mean_safe([r[k] for r in subset])
        return out

    overall: dict[str, Any] = {}
    by_category: dict[str, dict[str, Any]] = {}
    for pipe in PIPELINES:
        p_rows = [r for r in rows if r["pipeline"] == pipe]
        overall[pipe] = summarize(p_rows)
        by_category[pipe] = {}
        for cat in CATEGORIES:
            c_rows = [r for r in p_rows if r["category"] == cat]
            if c_rows:
                by_category[pipe][cat] = summarize(c_rows)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metric_methodology": "Ragas-formula LLM-as-judge metrics (pure-Python implementation)",
        "judge_model": judge_model,
        "top_k": TOP_K,
        "question_count": len({r["id"] for r in rows}),
        "overall": overall,
        "by_category": by_category,
        "items": rows,
    }


def _fmt(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.3f}{suffix}"


def render_markdown_report(results: dict[str, Any]) -> str:
    lines = [
        "# Hybrid GraphRAG Evaluation Report",
        "",
        "> **Methodology:** Ragas-formula LLM-as-judge metrics (pure-Python implementation using "
        f"`openai` structured JSON via Gemini `{results['judge_model']}` + local FastEmbed "
        f"`{DENSE_MODEL}` cosine similarity). `top_k={results['top_k']}`, "
        f"`n={results['question_count']}` questions.",
        "",
        "## Overall Comparison",
        "",
        "| Pipeline | Doc Hit | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall | Avg Latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pipe in PIPELINES:
        m = results["overall"][pipe]
        lines.append(
            f"| `{pipe}` | {_fmt(m['doc_hit_rate'])} | {_fmt(m['page_recall'])} | "
            f"{_fmt(m['full_page_coverage'])} | {_fmt(m['graph_page_coverage'])} | "
            f"{_fmt(m['faithfulness'])} | {_fmt(m['answer_relevancy'])} | "
            f"{_fmt(m['context_precision'])} | {_fmt(m['context_recall'])} | "
            f"{_fmt(m['latency_s'], 's')} |"
        )

    lines.extend(["", "## By Question Category", ""])
    for cat in CATEGORIES:
        has_cat = any(cat in results["by_category"][p] for p in PIPELINES)
        if not has_cat:
            continue
        lines.extend(
            [
                f"### Category: `{cat}`",
                "",
                "| Pipeline | n | Page Recall | Full Page Cov | Graph Page Cov | Faithfulness | Answer Rel | Context Prec | Context Recall |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pipe in PIPELINES:
            m = results["by_category"][pipe].get(cat)
            if not m:
                continue
            lines.append(
                f"| `{pipe}` | {m['n']} | {_fmt(m['page_recall'])} | "
                f"{_fmt(m['full_page_coverage'])} | {_fmt(m['graph_page_coverage'])} | "
                f"{_fmt(m['faithfulness'])} | {_fmt(m['answer_relevancy'])} | "
                f"{_fmt(m['context_precision'])} | {_fmt(m['context_recall'])} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid GraphRAG Evaluation Benchmark")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions")
    parser.add_argument("--skip-generate", action="store_true", help="Skip Stage A generation")
    parser.add_argument("--skip-judge", action="store_true", help="Skip Stage B judge scoring")
    parser.add_argument("--resume", action="store_true", help="Resume from existing prediction/score files")
    parser.add_argument(
        "--judge-model",
        type=str,
        default=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        help="Gemini model name for OpenAI-compatible judge calls",
    )
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.limit is not None:
        dataset = dataset[: args.limit]
    active_ids = {item["id"] for item in dataset}

    predictions: list[dict[str, Any]] = _load_json(PREDICTIONS_PATH, []) if args.resume else []
    scores: list[dict[str, Any]] = _load_json(SCORES_PATH, []) if args.resume else []

    if args.skip_generate and not predictions:
        predictions = _load_json(PREDICTIONS_PATH, [])
    if args.skip_judge and not scores:
        scores = _load_json(SCORES_PATH, [])

    dense_for_judge: TextEmbedding | None = None

    # ---------------- Stage A ----------------
    if not args.skip_generate:
        runner = EvalRunner()
        dense_for_judge = runner.dense_model
        try:
            done_pred_keys = {(p["pipeline"], p["id"]) for p in predictions}
            for item in dataset:
                print(f"\n[Stage A] {item['id']} ({item['category']}): {item['question'][:75]}...")
                for pipe in PIPELINES:
                    key = (pipe, item["id"])
                    if args.resume and key in done_pred_keys:
                        print(f"  - {pipe}: skipped (cached)")
                        continue
                    pred = runner.run_pipeline(pipe, item)
                    predictions = [p for p in predictions if (p["pipeline"], p["id"]) != key]
                    predictions.append(pred)
                    done_pred_keys.add(key)
                    dm = pred["deterministic_metrics"]
                    print(
                        f"  - {pipe}: {pred['latency_ms']} ms | "
                        f"doc_hit={dm['doc_hit_rate']} | page_recall={dm['page_recall']} | "
                        f"full_cov={dm['full_page_coverage']} | graph_cov={dm['graph_page_coverage']} | "
                        f"graph_facts={len(pred['graph_facts'])}"
                    )
                _save_json(PREDICTIONS_PATH, predictions)
        finally:
            runner.close()

    # Filter to active_ids for scoring/reporting
    active_predictions = [p for p in predictions if p["id"] in active_ids]

    # ---------------- Stage B ----------------
    if not args.skip_judge:
        if dense_for_judge is None:
            truststore.inject_into_ssl()
            dense_for_judge = TextEmbedding(model_name=DENSE_MODEL)
        judge = RagasFormulaJudge(dense_model=dense_for_judge, judge_model=args.judge_model)
        done_score_keys = {(s["pipeline"], s["id"]) for s in scores}

        for pred in active_predictions:
            key = (pred["pipeline"], pred["id"])
            if args.resume and key in done_score_keys:
                print(f"[Stage B] {pred['id']} / {pred['pipeline']}: skipped (cached)")
                continue
            print(f"\n[Stage B] Scoring {pred['id']} / {pred['pipeline']}...")
            s = judge.score_prediction(pred)
            scores = [x for x in scores if (x["pipeline"], x["id"]) != key]
            scores.append(s)
            done_score_keys.add(key)
            _save_json(SCORES_PATH, scores)
            print(
                f"  -> F={s['faithfulness']:.3f} | AR={s['answer_relevancy']:.3f} | "
                f"CP={s['context_precision']:.3f} | CR={s['context_recall']:.3f}"
            )

    active_scores = [s for s in scores if s["id"] in active_ids]
    results = aggregate_results(active_predictions, active_scores, judge_model=args.judge_model)
    _save_json(RESULTS_PATH, results)
    report_md = render_markdown_report(results)
    REPORT_PATH.write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 72)
    print(report_md)
    print(f"Saved: {PREDICTIONS_PATH.name}, {SCORES_PATH.name}, {RESULTS_PATH.name}, {REPORT_PATH.name}")


if __name__ == "__main__":
    main()
