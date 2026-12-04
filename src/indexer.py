import pickle
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

from src.config import PAPERS_DIR, ARTIFACTS_DIR, EMBED_MODEL_NAME
from src.extractor import extract_paper, Paper


def _corpus_text(p: Paper) -> str:
    """Text used for retrieval = title + abstract + methodology (NOT references)."""
    return f"{p.title}. {p.abstract} {p.methodology}".strip()


def build_index():
    pdfs = sorted(Path(PAPERS_DIR).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs in {PAPERS_DIR}")

    print(f"Extracting {len(pdfs)} papers...")
    papers = [extract_paper(p) for p in pdfs]

    corpus = [_corpus_text(p) for p in papers]

    # --- TF-IDF ---
    print("Fitting TF-IDF...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_df=0.85,
        min_df=2,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # --- Dense embeddings ---
    print(f"Embedding with {EMBED_MODEL_NAME}...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(
        corpus,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # --- Persist ---
    with open(ARTIFACTS_DIR / "papers.pkl", "wb") as f:
        pickle.dump(papers, f)
    with open(ARTIFACTS_DIR / "tfidf.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": tfidf_matrix}, f)
    np.save(ARTIFACTS_DIR / "embeddings.npy", embeddings)

    print(f"✓ Indexed {len(papers)} papers → {ARTIFACTS_DIR}")


if __name__ == "__main__":
    build_index()