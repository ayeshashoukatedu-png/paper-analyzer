import pickle
import re

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    ARTIFACTS_DIR, DENSE_WEIGHT, EMBED_MODEL_NAME,
    TFIDF_WEIGHT, TOP_K,
)

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 10


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def _normalize(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]."""
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


class HybridRetriever:
    def __init__(self, use_reranker: bool = False) -> None:
        papers_path = ARTIFACTS_DIR / "papers.pkl"
        if not papers_path.exists():
            raise FileNotFoundError(
                "Index not built. Run: python -m src.indexer"
            )

        with open(papers_path, "rb") as f:
            self.papers = pickle.load(f)

        # Load BM25 (used for sparse scoring)
        with open(ARTIFACTS_DIR / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)

        # Load dense embeddings
        self.embeddings = np.load(ARTIFACTS_DIR / "embeddings.npy")
        self.model = SentenceTransformer(EMBED_MODEL_NAME)

        self.use_reranker = use_reranker
        self.reranker = CrossEncoder(CROSS_ENCODER_NAME) if use_reranker else None

    def _sparse_scores(self, query: str) -> np.ndarray:
        """BM25 scores for the query, normalized to [0,1]."""
        tokens = _tokenize(query)
        if not tokens:
            return np.zeros(len(self.papers))
        scores = np.array(self.bm25.get_scores(tokens), dtype=float)
        return _normalize(scores)

    def _dense_scores(self, query: str) -> np.ndarray:
        q_emb = self.model.encode([query], normalize_embeddings=True)
        return (q_emb @ self.embeddings.T).ravel()

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        query = query.strip()
        if not query:
            return []

        bm25_scores = self._sparse_scores(query)
        dense_scores = self._dense_scores(query)
        hybrid = TFIDF_WEIGHT * bm25_scores + DENSE_WEIGHT * dense_scores

        if not self.use_reranker:
            order = np.argsort(hybrid)[::-1][:top_k]
            return [
                {
                    "paper": self.papers[int(i)],
                    "score": float(hybrid[i]),
                    "tfidf": float(bm25_scores[i]),   # field kept as 'tfidf' for UI compatibility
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
                "tfidf": float(bm25_scores[i]),
                "dense": float(dense_scores[i]),
                "rerank": float(final_scores[j]),
            }
            for j, i in enumerate(final_idx)
        ]