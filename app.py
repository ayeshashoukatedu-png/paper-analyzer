import argparse

from src.config import TOP_K
from src.retriever import HybridRetriever
from src.summarizer import LLMError, summarize
from src.utils import truncate

_BADGES = {
    "supported": "✅ Claims found in source text",
    "partially_supported": "⚠️ Partially supported (check flagged items)",
    "unsupported": "❌ Unsupported claims detected",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Academic paper semantic search")
    ap.add_argument("query", help="research question or keywords")
    ap.add_argument("-k", type=int, default=TOP_K, help="number of results")
    ap.add_argument("--summarize", action="store_true",
                    help="add LLM structured summary")
    ap.add_argument("--rerank", action="store_true",
                    help="enable cross-encoder re-ranking (slower)")
    ap.add_argument("--sparse", choices=["tfidf", "bm25"], default="tfidf",
                    help="Sparse retriever: tfidf (default) or bm25")
    args = ap.parse_args()

    retriever = HybridRetriever(use_reranker=args.rerank, sparse=args.sparse)
    hits = retriever.search(args.query, top_k=args.k)

    if not hits:
        print("No results.")
        return

    mode = "with cross-encoder" if args.rerank else "baseline (bi-encoder)"
    print(f"\n[sparse: {args.sparse} | retrieval mode: {mode}]")

    for rank, hit in enumerate(hits, 1):
        p = hit["paper"]
        rerank = hit.get("rerank")
        rerank_str = f"rerank={rerank:.3f}" if rerank is not None else "rerank=n/a"

        print("\n" + "=" * 72)
        print(f"#{rank}  {p.title}")
        print(f"      score={hit['score']:.3f}  "
              f"(sparse={hit['sparse']:.2f}, dense={hit['dense']:.2f}, {rerank_str})")
        print(f"      file : {p.filename}")
        print(f"      abstract: {truncate(p.abstract, 300)}")

        if args.summarize:
            try:
                s = summarize(p)
            except LLMError as e:
                print(f"\n   (LLM summary unavailable: {e.user_message})")
                continue
            badge = _BADGES.get(s.get("verdict"), "?")
            print(f"\n   ── LLM Summary [{badge} | lexical support: {s['confidence_score']:.2f}] ──")
            print(f"   Problem   : {s['problem']}")
            print(f"   Method    : {s['method']}")
            print(f"   Result    : {s['key_result']}")
            print(f"   Limits    : {s['limitations']}")
            for c in s["claims"]:
                for issue in c["issues"]:
                    print(f"   ! {c['field']}: {issue}")
            print(f"   [Source: {p.filename}]")


if __name__ == "__main__":
    main()
