import os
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
from src.index_check import ARTIFACT_FILES, build_manifest, write_manifest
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
    skipped: list[str] = []
    for p in pdfs:
        if p.stem in seen_ids:
            log.warning(f"Skipping duplicate: {p.name}")
            continue
        seen_ids.add(p.stem)
        try:
            papers.append(extract_paper(p))
        except Exception as e:          # one corrupt PDF must not abort the whole index
            log.warning(f"Skipping unreadable PDF {p.name}: {e}")
            skipped.append(p.name)
    if not papers:
        raise RuntimeError("No PDF could be extracted; nothing to index")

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
            batch_size=64,
        )

    # --- Persist ---
    # Write every artifact to a temp file first, then swap them in and write the
    # manifest last, so an interrupted build is detectable (checksum mismatch)
    # instead of silently leaving a half-new index.
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = {name: ARTIFACTS_DIR / (name + ".tmp") for name in ARTIFACT_FILES}
    with open(tmp["papers.pkl"], "wb") as f:
        pickle.dump(papers, f)
    with open(tmp["tfidf.pkl"], "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": tfidf_matrix}, f)
    with open(tmp["bm25.pkl"], "wb") as f:
        pickle.dump(bm25, f)
    with open(tmp["embeddings.npy"], "wb") as f:
        np.save(f, embeddings, allow_pickle=False)

    manifest = build_manifest(tmp, len(papers), EMBED_MODEL_NAME, skipped)
    for name, path in tmp.items():
        os.replace(path, ARTIFACTS_DIR / name)
    write_manifest(ARTIFACTS_DIR, manifest)

    log.info(f"✓ Indexed {len(papers)} papers ({len(skipped)} skipped) → {ARTIFACTS_DIR}")


if __name__ == "__main__":
    build_index()