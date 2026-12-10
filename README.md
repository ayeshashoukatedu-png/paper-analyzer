# 📚 Academic Paper Analyzer

A production-style hybrid search engine for Computer Science research papers. 
It extracts metadata directly from PDFs and uses a combination of sparse (TF-IDF / BM25) and dense (BGE) embeddings to rank papers semantically, rather than just by keyword matching. 
🚀 **[Try the Live Demo on Streamlit Cloud](https://paper-analyzers.streamlit.app/)**
It also features an optional **LLM Summarizer** (via Groq) with a **Citation Verification** layer to prevent hallucinations, generating structured digests (Problem, Method, Result, Limits) for each paper.

> **Evaluation status:** the bundled benchmark is a 10-query smoke test (queries largely paraphrase
> paper titles), so it cannot support claims about real-world retrieval quality. An earlier
> README quoted MRR 0.950 / Hit@5 1.000; two of its 13 labels matched no indexed paper, and
> those figures have not been reproduced. Run `python -m eval.evaluate` (reports 95% bootstrap
> intervals) and see `eval/LABELING.md` for how to build a larger, independent benchmark.

![UI Screenshot](screenshot.png)

## ✨ Features
- **Layout-Aware PDF Extraction:** Uses PyMuPDF to detect and cleanly extract titles, abstracts, and methodology sections, ignoring references and arXiv watermarks.
- **Hybrid Retrieval:** Blends sparse retrieval (**TF-IDF** or **BM25**) with dense **BAAI/bge-small-en-v1.5** embeddings to capture both exact technical terms and semantic meaning.
- **Two-Stage Re-ranking:** Includes an optional cross-encoder (`ms-marco-MiniLM-L-6-v2`) for high-precision re-ranking on large corpora.
- **RAGAS-Aligned Evaluation:** Measures both traditional IR metrics (MRR, Hit@k) and RAG-specific context metrics (Context Precision, Context Recall) to quantify retrieval quality.
- **Structured LLM Summaries:** Optional integration with Groq (`openai/gpt-oss-20b`) to extract `Problem / Method / Result / Limits` from each paper's abstract using cached JSON responses.
- **Evidence Check (heuristic):** each summary claim is checked against the extracted text: numbers must appear in the source, content words must be found in the best-matching sentences (the closest sentence is shown), names/acronyms must occur in the source, and negation must agree. Result: supported / partially supported / unsupported. This catches invented numbers and names and unsupported content; it **cannot** detect paraphrased contradictions or guarantee correctness (an entailment model or human review is needed for that). Thresholds are uncalibrated defaults.
- **Index integrity:** `python -m src.indexer` writes a `manifest.json` (counts, library versions, SHA-256 per file) and swaps files in atomically; the app refuses a damaged or inconsistent index and offers a rebuild. Artifacts are loaded with a restricted unpickler.
- **Tests:** `python -m pytest` (unit tests on synthetic data; they do not replace validation on real PDFs). `python -m eval.extraction_eval` measures title/abstract accuracy against the arXiv metadata saved by `bulk_download.py`.
- **Interactive UI:** Built with Streamlit for rapid querying, abstract exploration, and LLM summarization.
- **Evaluated with Math:** Includes a built-in IR harness to measure Precision@k, Hit@k, and MRR.
## 🏗️ Architecture

```mermaid
graph LR
    A[PDFs] -->|PyMuPDF| B(Section Extractor)
    B --> C{Indexer}
    C -->|Scikit-Learn| D[TF-IDF Matrix]
    C -->|rank-bm25| D2[BM25 Index]
    C -->|SentenceTransformers| E[Dense Embeddings]
    
    F[User Query] --> G{Hybrid Retriever}
    D --> G
    D2 --> G
    E --> G
    
    G -->|Top 10 Candidates| H{Cross-Encoder}
    H -->|Top 5| I[Streamlit UI]
    
    I -->|Optional| J(Groq LLM Summarizer)
    J --> K{Citation Verifier}
    K -->|Pass| L[✅ Verified]
    K -->|Fail| M[⚠️ Unverified]