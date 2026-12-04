"""
Evaluate retrieval quality — A/B baseline vs. cross-encoder reranking.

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


def _run_mode(mode: str, use_rerank: bool, queries: list[dict], top_k: int) -> dict:
    print(f"\n{'=' * 80}\nMode: {mode}\n{'=' * 80}")
    retriever = HybridRetriever(use_reranker=use_rerank)

    precisions, hits, reciprocal_ranks, latencies = [], [], [], []
    print(f"\n{'#':<3} {'Query':<50} {'P@k':<6} {'Hit':<5} {'RR':<5} {'ms':<6}")
    print("-" * 80)

    for i, q in enumerate(queries, 1):
        t0 = time.perf_counter()
        results = retriever.search(q["query"], top_k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000

        titles = [r["paper"].title for r in results]
        rel_flags = [_is_relevant(t, q["relevant_titles"]) for t in titles]

        precision = sum(rel_flags) / len(rel_flags) if rel_flags else 0.0
        hit = 1 if any(rel_flags) else 0
        rr = next((1.0 / (j + 1) for j, flag in enumerate(rel_flags) if flag), 0.0)

        precisions.append(precision)
        hits.append(hit)
        reciprocal_ranks.append(rr)
        latencies.append(latency_ms)

        short = q["query"][:48] + ("…" if len(q["query"]) > 48 else "")
        print(f"{i:<3} {short:<50} {precision:<6.2f} {hit:<5} {rr:<5.2f} {latency_ms:<6.0f}")

    avg_p = sum(precisions) / len(precisions)
    avg_hit = sum(hits) / len(hits)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    avg_lat = sum(latencies) / len(latencies)

    print("-" * 80)
    print(f"Precision@{top_k}={avg_p:.3f}  Hit@{top_k}={avg_hit:.3f}  "
        f"MRR={mrr:.3f}  Latency={avg_lat:.0f}ms")

    return {"precision": avg_p, "hit": avg_hit, "mrr": mrr, "latency_ms": avg_lat}


def evaluate(top_k: int = TOP_K) -> dict:
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    results = {}
    results["baseline"] = _run_mode("baseline (bi-encoder)", False, queries, top_k)
    results["reranked"] = _run_mode("with cross-encoder", True, queries, top_k)

    print(f"\n{'=' * 80}\nSUMMARY\n{'=' * 80}")
    print(f"{'Mode':<25} {'P@k':<8} {'Hit@k':<8} {'MRR':<8} {'ms':<6}")
    print("-" * 60)
    for mode, m in results.items():
        print(f"{mode:<25} {m['precision']:<8.3f} {m['hit']:<8.3f} "
            f"{m['mrr']:<8.3f} {m['latency_ms']:<6.0f}")

    b, r = results["baseline"], results["reranked"]
    print(f"\nDelta (rerank - baseline):")
    print(f"  Precision@{top_k}: {r['precision'] - b['precision']:+.3f}")
    print(f"  Hit@{top_k}:       {r['hit'] - b['hit']:+.3f}")
    print(f"  MRR:              {r['mrr'] - b['mrr']:+.3f}")
    print(f"  Latency (ms):     {r['latency_ms'] - b['latency_ms']:+.0f}")

    return results


if __name__ == "__main__":
    evaluate()