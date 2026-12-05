"""
Evaluate retrieval quality — A/B TF-IDF vs BM25 vs Cross-Encoder.
Includes standard IR metrics (P@k, Hit@k, MRR) and RAGAS-style 
context metrics (Context Precision, Context Recall).

Usage:
    python -m eval.evaluate
"""
import json
import time
from pathlib import Path

from src.retriever import HybridRetriever
from src.config import TOP_K

EVAL_DIR = Path(__file__).resolve().parent
QUERIES_PATH = EVAL_DIR / "queries.json"


def _is_relevant(paper_title: str, relevant_titles: list[str]) -> bool:
    pt = paper_title.lower().strip()
    for rt in relevant_titles:
        r = rt.lower().strip()
        if r in pt or pt in r:
            return True
        if len(r) >= 40 and r[:40] in pt:
            return True
    return False


def _calculate_context_metrics(retrieved_titles: list[str], relevant_titles: list[str]):
    """Calculate RAGAS-style Context Precision and Recall."""
    # 1. Map retrieved titles to boolean relevance
    rel_flags = [_is_relevant(t, relevant_titles) for t in retrieved_titles]
    
    # 2. Context Recall: How many of the known relevant docs were retrieved?
    # (If the benchmark only lists 1 relevant doc, this is 1.0 if hit, 0.0 if missed)
    hits = sum(rel_flags)
    context_recall = hits / len(relevant_titles) if relevant_titles else 0.0
    # Cap at 1.0 (in case retrieved has duplicates or substring matches)
    context_recall = min(context_recall, 1.0)

    # 3. Context Precision: Average precision at relevant ranks
    if hits == 0:
        context_precision = 0.0
    else:
        precision_sum = 0.0
        num_relevant_so_far = 0
        for i, is_rel in enumerate(rel_flags):
            if is_rel:
                num_relevant_so_far += 1
                precision_sum += num_relevant_so_far / (i + 1)
        context_precision = precision_sum / hits

    return context_precision, context_recall


def _run_mode(mode: str, use_rerank: bool, queries: list[dict], top_k: int, sparse: str) -> dict:
    print(f"\n{'=' * 80}\nMode: {mode}  (sparse={sparse}, rerank={'on' if use_rerank else 'off'})\n{'=' * 80}")
    retriever = HybridRetriever(use_reranker=use_rerank, sparse=sparse)

    precisions, hits, reciprocal_ranks, latencies = [], [], [], []
    ctx_precisions, ctx_recalls = [], []

    print(f"\n{'#':<3} {'Query':<35} {'P@k':<5} {'Hit':<4} {'RR':<5} {'CP@k':<5} {'CR@k':<5} {'ms':<5}")
    print("-" * 80)

    for i, q in enumerate(queries, 1):
        t0 = time.perf_counter()
        results = retriever.search(q["query"], top_k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000

        titles = [r["paper"].title for r in results]
        rel_flags = [_is_relevant(t, q["relevant_titles"]) for t in titles]

        # Standard Metrics
        precision = sum(rel_flags) / len(rel_flags) if rel_flags else 0.0
        hit = 1 if any(rel_flags) else 0
        rr = next((1.0 / (j + 1) for j, flag in enumerate(rel_flags) if flag), 0.0)

        # RAGAS Context Metrics
        cp, cr = _calculate_context_metrics(titles, q["relevant_titles"])

        precisions.append(precision)
        hits.append(hit)
        reciprocal_ranks.append(rr)
        latencies.append(latency_ms)
        ctx_precisions.append(cp)
        ctx_recalls.append(cr)

        short = q["query"][:33] + ("…" if len(q["query"]) > 33 else "")
        print(f"{i:<3} {short:<35} {precision:<5.2f} {hit:<4} {rr:<5.2f} {cp:<5.2f} {cr:<5.2f} {latency_ms:<5.0f}")

    avg_p = sum(precisions) / len(precisions)
    avg_hit = sum(hits) / len(hits)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    avg_lat = sum(latencies) / len(latencies)
    avg_cp = sum(ctx_precisions) / len(ctx_precisions)
    avg_cr = sum(ctx_recalls) / len(ctx_recalls)

    print("-" * 80)
    print(f"Precision@{top_k}={avg_p:.3f}  Hit@{top_k}={avg_hit:.3f}  MRR={mrr:.3f}  "
        f"CP@{top_k}={avg_cp:.3f}  CR@{top_k}={avg_cr:.3f}  Latency={avg_lat:.0f}ms")

    return {
        "precision": avg_p, "hit": avg_hit, "mrr": mrr, "latency_ms": avg_lat,
        "context_precision": avg_cp, "context_recall": avg_cr
    }


def evaluate(top_k: int = TOP_K) -> dict:
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    results = {}
    configs = [
        ("TF-IDF baseline", False, "tfidf"),
        ("BM25 baseline", False, "bm25"),
        ("TF-IDF + reranker", True, "tfidf"),
    ]
    
    for mode_name, rerank, sparse in configs:
        results[mode_name] = _run_mode(mode_name, rerank, queries, top_k, sparse)

    print(f"\n{'=' * 80}\nSUMMARY\n{'=' * 80}")
    print(f"{'Mode':<20} {'P@k':<6} {'Hit':<5} {'MRR':<6} {'CP@k':<6} {'CR@k':<6} {'ms':<5}")
    print("-" * 60)
    for mode, m in results.items():
        print(f"{mode:<20} {m['precision']:<6.3f} {m['hit']:<5.3f} "
            f"{m['mrr']:<6.3f} {m['context_precision']:<6.3f} "
            f"{m['context_recall']:<6.3f} {m['latency_ms']:<5.0f}")

    return results


if __name__ == "__main__":
    evaluate()