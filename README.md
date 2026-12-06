# 📚 Academic Paper Analyzer

A production-style hybrid search engine for Computer Science research papers. 
It extracts metadata directly from PDFs and uses a combination of sparse (TF-IDF / BM25) and dense (BGE) embeddings to rank papers semantically, rather than just by keyword matching. 
🚀 **[Try the Live Demo on Streamlit Cloud](https://paper-analyzers.streamlit.app/)**
It also features an optional **LLM Summarizer** (via Groq) with a **Citation Verification** layer to prevent hallucinations, generating structured digests (Problem, Method, Result, Limits) for each paper.

> **Core Benchmark:** MRR = 0.950, Hit@5 = 1.000 on a hand-labeled 10-query test set.

![UI Screenshot](screenshot.png)

## ✨ Features
- **Layout-Aware PDF Extraction:** Uses PyMuPDF to detect and cleanly extract titles, abstracts, and methodology sections, ignoring references and arXiv watermarks.
- **Hybrid Retrieval:** Blends sparse retrieval (**TF-IDF** or **BM25**) with dense **BAAI/bge-small-en-v1.5** embeddings to capture both exact technical terms and semantic meaning.
- **Two-Stage Re-ranking:** Includes an optional cross-encoder (`ms-marco-MiniLM-L-6-v2`) for high-precision re-ranking on large corpora.
- **RAGAS-Aligned Evaluation:** Measures both traditional IR metrics (MRR, Hit@k) and RAG-specific context metrics (Context Precision, Context Recall) to quantify retrieval quality.
- **Structured LLM Summaries:** Optional integration with Groq (`openai/gpt-oss-20b`) to extract `Problem / Method / Result / Limits` from each paper's abstract using cached JSON responses.
- **Citation Verification:** An algorithmic check that compares the LLM's output vocabulary against the original abstract. If the overlap is below 30%, the summary is flagged as "Unverified" to prevent hallucinations.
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