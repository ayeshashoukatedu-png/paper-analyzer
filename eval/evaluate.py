"""
Evaluate retrieval quality with confidence intervals.

Labels live in eval/queries.json as `relevant_files` (exact PDF file names), which
avoids the fragile title-substring matching used before. The run refuses to start
if any label does not match an indexed file.

Usage:
    python -m eval.evaluate                 # all configurations
    python -m eval.evaluate --out eval/results/run1.json

Interpretation: with only a handful of queries the 95% bootstrap intervals are very
wide, and queries that paraphrase a paper's title mostly measure title matching.
Grow and independently label the benchmark (see eval/LABELING.md) before drawing
conclusions about which configuration is better.
"""
import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from eval.metrics import (
    average_precision, bootstrap_ci, hit_at_k, ndcg_at_k, precision_at_k,
    recall_at_k, reciprocal_rank,
)
from eval.validate_labels import validate_queries
from src.config import TOP_K
from src.retriever import HybridRetriever

EVAL_DIR = Path(__file__).resolve().parent
QUERIES_PATH = EVAL_DIR / "queries.json"

CONFIGS = [
    # (name, rerank, sparse, fusion)
    ("TF-IDF baseline", False, "tfidf", "weighted"),
    ("BM25 baseline", False, "bm25", "weighted"),
    ("TF-IDF + reranker", True, "tfidf", "weighted"),
    ("TF-IDF minmax fusion", False, "tfidf", "minmax"),
    ("TF-IDF RRF fusion", False, "tfidf", "rrf"),
    ("BM25 RRF fusion", False, "bm25", "rrf"),
]
METRICS = ("precision", "recall", "hit", "mrr", "ndcg", "ap")


def _run_config(name, rerank, sparse, fusion, queries, top_k) -> dict:
    retriever = HybridRetriever(use_reranker=rerank, sparse=sparse, fusion=fusion)
    per_query = {m: [] for m in METRICS}
    latencies, details = [], []
    for q in queries:
        rel = set(q["relevant_files"])
        t0 = time.perf_counter()
        results = retriever.search(q["query"], top_k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000)
        flags = [r["paper"].filename in rel for r in results]
        n_rel = len(rel)
        vals = {
            "precision": precision_at_k(flags, top_k),
            "recall": recall_at_k(flags, n_rel, top_k),
            "hit": hit_at_k(flags, top_k),
            "mrr": reciprocal_rank(flags),
            "ndcg": ndcg_at_k(flags, n_rel, top_k),
            "ap": average_precision(flags, n_rel, top_k),
        }
        for m in METRICS:
            per_query[m].append(vals[m])
        details.append({"query": q["query"], "retrieved": [r["paper"].filename for r in results], **vals})
    summary = {m: dict(zip(("mean", "ci_low", "ci_high"), bootstrap_ci(per_query[m]))) for m in METRICS}
    summary["latency_ms_mean"] = sum(latencies) / len(latencies)
    return {"name": name, "rerank": rerank, "sparse": sparse, "fusion": fusion,
            "summary": summary, "per_query": details}


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=EVAL_DIR,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def evaluate(top_k: int = TOP_K, out: str | None = None) -> dict:
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    probe = HybridRetriever()
    problems = validate_queries(queries, [p.filename for p in probe.papers])
    if problems:
        raise SystemExit("Invalid evaluation labels:\n  " + "\n  ".join(problems))

    runs = []
    for cfg in CONFIGS:
        print(f"running {cfg[0]} ...")
        runs.append(_run_config(*cfg, queries, top_k))

    print(f"\nk={top_k}  queries={len(queries)}  corpus={len(probe.papers)} papers  (95% bootstrap CI)")
    header = f"{'Config':<24}" + "".join(f"{m:<22}" for m in METRICS) + "ms"
    print(header + "\n" + "-" * len(header))
    for r in runs:
        row = f"{r['name']:<24}"
        for m in METRICS:
            s = r["summary"][m]
            row += f"{s['mean']:.2f} [{s['ci_low']:.2f},{s['ci_high']:.2f}]".ljust(22)
        print(row + f"{r['summary']['latency_ms_mean']:.0f}")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(), "top_k": top_k, "n_queries": len(queries),
        "corpus_size": len(probe.papers), "runs": runs,
    }
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=2))
        print(f"\nsaved {out}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--out", default=None, help="write full JSON report here")
    args = ap.parse_args()
    evaluate(args.top_k, args.out)
