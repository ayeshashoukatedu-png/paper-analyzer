import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    ARTIFACTS_DIR, DENSE_WEIGHT, EMBED_MODEL_NAME,
    QUERY_PREFIX, TFIDF_WEIGHT, TOP_K,
)
from src.fusion import fuse
from src.index_check import IndexProblem, check_counts, index_stamp, read_manifest, verify_files
from src.safe_pickle import load_pickle

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 10


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def _normalize(scores: np.ndarray) -> np.ndarray:
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


# Models and index data are process-wide singletons (issue C12): creating several
# retrievers (e.g. toggling sparse mode or reranking in the UI) no longer loads a
# fresh copy of every model.
@lru_cache(maxsize=1)
def _embedder(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


@lru_cache(maxsize=1)
def _cross_encoder(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name)


@lru_cache(maxsize=2)
def _load_index(art_dir: str, stamp: tuple):
    d = Path(art_dir)
    if not (d / "papers.pkl").exists():
        raise FileNotFoundError("Index not built. Run: python -m src.indexer")
    problems = verify_files(d)
    if problems:
        raise IndexProblem("; ".join(problems))

    papers = load_pickle(d / "papers.pkl")
    tfidf = load_pickle(d / "tfidf.pkl")
    bm25 = load_pickle(d / "bm25.pkl")
    embeddings = np.load(d / "embeddings.npy", allow_pickle=False)

    problems = check_counts(
        len(papers), embeddings.shape[0], tfidf["matrix"].shape[0],
        getattr(bm25, "corpus_size", len(papers)),
        manifest=read_manifest(d), embed_model=EMBED_MODEL_NAME,
    )
    if problems:
        raise IndexProblem("; ".join(problems))
    return papers, tfidf["vectorizer"], tfidf["matrix"], bm25, embeddings


class HybridRetriever:
    def __init__(self, use_reranker: bool = False, sparse: str = "tfidf",
                 fusion: str = "weighted") -> None:
        """sparse: 'tfidf' (default) or 'bm25'. fusion: 'weighted' (default), 'minmax', 'rrf'."""
        if sparse not in ("tfidf", "bm25"):
            raise ValueError(f"sparse must be 'tfidf' or 'bm25', got {sparse!r}")
        if fusion not in ("weighted", "minmax", "rrf"):
            raise ValueError(f"fusion must be weighted/minmax/rrf, got {fusion!r}")

        (self.papers, self.vectorizer, self.tfidf_matrix,
         self.bm25, self.embeddings) = _load_index(str(ARTIFACTS_DIR), index_stamp(ARTIFACTS_DIR))

        self.model = _embedder(EMBED_MODEL_NAME)
        self.sparse_mode = sparse
        self.fusion = fusion
        self.use_reranker = use_reranker
        self.reranker = _cross_encoder(CROSS_ENCODER_NAME) if use_reranker else None

    def _sparse_scores(self, query: str) -> np.ndarray:
        if self.sparse_mode == "bm25":
            tokens = _tokenize(query)
            if not tokens:
                return np.zeros(len(self.papers))
            return _normalize(np.array(self.bm25.get_scores(tokens), dtype=float))
        return cosine_similarity(
            self.vectorizer.transform([query]), self.tfidf_matrix
        ).ravel()

    def _dense_scores(self, query: str) -> np.ndarray:
        q_emb = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        return (q_emb @ self.embeddings.T).ravel()

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        query = query.strip()
        if not query:
            return []

        sparse_scores = self._sparse_scores(query)
        dense_scores = self._dense_scores(query)
        hybrid = fuse(sparse_scores, dense_scores, self.fusion, TFIDF_WEIGHT, DENSE_WEIGHT)

        if not self.use_reranker:
            order = np.argsort(hybrid)[::-1][:top_k]
            return [
                {
                    "paper": self.papers[int(i)],
                    "score": float(hybrid[i]),
                    "sparse": float(sparse_scores[i]),
                    "dense": float(dense_scores[i]),
                    "rerank": None,
                }
                for i in order
            ]

        n_candidates = min(RERANK_CANDIDATES, len(self.papers))
        candidate_idx = np.argsort(hybrid)[::-1][:n_candidates]

        pairs = [(query, self.papers[int(i)].full_text[:2000]) for i in candidate_idx]
        rerank_scores = self.reranker.predict(pairs)

        rerank_order = np.argsort(rerank_scores)[::-1][:top_k]
        final_idx = candidate_idx[rerank_order]
        final_scores = rerank_scores[rerank_order]

        return [
            {
                "paper": self.papers[int(i)],
                "score": float(final_scores[j]),
                "sparse": float(sparse_scores[i]),
                "dense": float(dense_scores[i]),
                "rerank": float(final_scores[j]),
            }
            for j, i in enumerate(final_idx)
        ]
