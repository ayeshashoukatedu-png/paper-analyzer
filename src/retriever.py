import pickle

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    ARTIFACTS_DIR, DENSE_WEIGHT, EMBED_MODEL_NAME,
    TFIDF_WEIGHT, TOP_K,
)

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 10


class HybridRetriever:
    def __init__(self, use_reranker: bool = False) -> None:
        papers_path = ARTIFACTS_DIR / "papers.pkl"
        if not papers_path.exists():
            raise FileNotFoundError(
                "Index not built. Run: python -m src.indexer"
            )

        with open(papers_path, "rb") as f:
            self.papers = pickle.load(f)
        with open(ARTIFACTS_DIR / "tfidf.pkl", "rb") as f:
            data = pickle.load(f)
            self.vectorizer = data["vectorizer"]
            self.tfidf_matrix = data["matrix"]

        self.embeddings = np.load(ARTIFACTS_DIR / "embeddings.npy")
        self.model = SentenceTransformer(EMBED_MODEL_NAME)

        self.use_reranker = use_reranker
        self.reranker = CrossEncoder(CROSS_ENCODER_NAME) if use_reranker else None

    def _bi_encoder_scores(self, query: str):
        tfidf_scores = cosine_similarity(
            self.vectorizer.transform([query]), self.tfidf_matrix
        ).ravel()
        q_emb = self.model.encode([query], normalize_embeddings=True)
        dense_scores = (q_emb @ self.embeddings.T).ravel()
        hybrid = TFIDF_WEIGHT * tfidf_scores + DENSE_WEIGHT * dense_scores
        return tfidf_scores, dense_scores, hybrid

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        query = query.strip()
        if not query:
            return []

        tfidf_scores, dense_scores, hybrid = self._bi_encoder_scores(query)

        if not self.use_reranker:
            order = np.argsort(hybrid)[::-1][:top_k]
            return [
                {
                    "paper": self.papers[int(i)],
                    "score": float(hybrid[i]),
                    "tfidf": float(tfidf_scores[i]),
                    "dense": float(dense_scores[i]),
                    "rerank": None,
                }
                for i in order
            ]

        n_candidates = min(RERANK_CANDIDATES, len(self.papers))
        candidate_idx = np.argsort(hybrid)[::-1][:n_candidates]

        pairs = [(query, self.papers[int(i)].full_text[:2000]) for i in candidate_idx]
                # type: ignore — Pylance misreads CrossEncoder.predict return type
        rerank_scores = self.reranker.predict(pairs)  # type: ignore
        rerank_order = np.argsort(rerank_scores)[::-1][:top_k]
        final_idx = candidate_idx[rerank_order]
        final_scores = rerank_scores[rerank_order]

        return [
            {
                "paper": self.papers[int(i)],
                "score": float(final_scores[j]),
                "tfidf": float(tfidf_scores[i]),
                "dense": float(dense_scores[i]),
                "rerank": float(final_scores[j]),
            }
            for j, i in enumerate(final_idx)
        ]