import pickle
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

from src.config import (
    ARTIFACTS_DIR, EMBED_MODEL_NAME, PAPERS_DIR,
)
from src.extractor import Paper, extract_paper
from src.utils import log, timer


def _retrieval_text(p: Paper) -> str:
    parts = [p.title, p.abstract, p.methodology]
    text = " ".join(x for x in parts if x).strip()
    return text or p.full_text[:2000]


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenization for BM25."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def build_index() -> None:
    pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {PAPERS_DIR}")

    log.info(f"Found {len(pdfs)} PDFs")

    papers: list[Paper] = []
    seen_ids: set[str] = set()
    for p in pdfs:
        if p.stem in seen_ids:
            log.warning(f"Skipping duplicate: {p.name}")
            continue
        seen_ids.add(p.stem)
        papers.append(extract_paper(p))

    corpus = [_retrieval_text(p) for p in papers]

    # --- TF-IDF (kept for backwards compatibility & hybrid weighting) ---
    min_df = 2 if len(papers) >= 5 else 1
    with timer("TF-IDF fit"):
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_df=0.85,
            min_df=min_df,
            stop_words="english",
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)

    # --- BM25 ---
    with timer("BM25 fit"):
        tokenized_corpus = [_tokenize(doc) for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)

    # --- Dense embeddings ---
    with timer(f"embedding ({EMBED_MODEL_NAME})"):
        model = SentenceTransformer(EMBED_MODEL_NAME)
        embeddings = model.encode(
            corpus,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=16,
        )

    # --- Persist ---
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "papers.pkl", "wb") as f:
        pickle.dump(papers, f)
    with open(ARTIFACTS_DIR / "tfidf.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": tfidf_matrix}, f)
    with open(ARTIFACTS_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    np.save(ARTIFACTS_DIR / "embeddings.npy", embeddings)

    log.info(f"✓ Indexed {len(papers)} papers → {ARTIFACTS_DIR}")


if __name__ == "__main__":
    build_index()