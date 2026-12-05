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
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


class HybridRetriever:
    def __init__(self, use_reranker: bool = False, sparse: str = "tfidf") -> None:
        """sparse: 'tfidf' (default, better on small corpora) or 'bm25'."""
        if sparse not in ("tfidf", "bm25"):
            raise ValueError(f"sparse must be 'tfidf' or 'bm25', got {sparse!r}")

        papers_path = ARTIFACTS_DIR / "papers.pkl"
        if not papers_path.exists():
            raise FileNotFoundError("Index not built. Run: python -m src.indexer")

        with open(papers_path, "rb") as f:
            self.papers = pickle.load(f)

        with open(ARTIFACTS_DIR / "tfidf.pkl", "rb") as f:
            data = pickle.load(f)
            self.vectorizer = data["vectorizer"]
            self.tfidf_matrix = data["matrix"]

        with open(ARTIFACTS_DIR / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)

        self.embeddings = np.load(ARTIFACTS_DIR / "embeddings.npy")
        self.model = SentenceTransformer(EMBED_MODEL_NAME)

        self.sparse_mode = sparse
        self.use_reranker = use_reranker
        self.reranker = CrossEncoder(CROSS_ENCODER_NAME) if use_reranker else None

    def _sparse_scores(self, query: str) -> np.ndarray:
        if self.sparse_mode == "bm25":
            tokens = _tokenize(query)
            if not tokens:
                return np.zeros(len(self.papers))
            return _normalize(np.array(self.bm25.get_scores(tokens), dtype=float))
        # tfidf
        return cosine_similarity(
            self.vectorizer.transform([query]), self.tfidf_matrix
        ).ravel()

    def _dense_scores(self, query: str) -> np.ndarray:
        q_emb = self.model.encode([query], normalize_embeddings=True)
        return (q_emb @ self.embeddings.T).ravel()

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        query = query.strip()
        if not query:
            return []

        sparse_scores = self._sparse_scores(query)
        dense_scores = self._dense_scores(query)
        hybrid = TFIDF_WEIGHT * sparse_scores + DENSE_WEIGHT * dense_scores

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