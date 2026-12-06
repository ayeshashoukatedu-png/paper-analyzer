"""
Streamlit UI for the Academic Paper Analyzer.

Run:
    streamlit run ui.py
"""
import os
import streamlit as st
from pathlib import Path

# 1. Load Streamlit Secrets FIRST (before importing summarizer)
if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    key = st.secrets["GROQ_API_KEY"]
    st.sidebar.success(f"✅ API Key loaded: {key[:5]}...{key[-4:]}")
else:
    st.sidebar.error("❌ GROQ_API_KEY NOT FOUND in Secrets")

# 2. Now import the rest of the modules
from src.config import TOP_K, ARTIFACTS_DIR
from src.retriever import HybridRetriever
from src.summarizer import summarize


# ---------- Page config ----------
st.set_page_config(
    page_title="Paper Analyzer",
    page_icon="📚",
    layout="wide",
)

# ---------- Title & subtitle ----------
st.title("📚 Academic Paper Analyzer")
st.caption(
    "Hybrid semantic search over a folder of CS papers — "
    "TF-IDF + dense embeddings with optional cross-encoder re-ranking."
)

# ---------- Auto-build index if missing (Crucial for Cloud Deployment) ----------
if not (ARTIFACTS_DIR / "papers.pkl").exists():
    with st.spinner("First-time setup: Building search index from PDFs (this takes ~30 seconds)..."):
        from src.indexer import build_index
        build_index()

# ---------- Sidebar controls ----------
with st.sidebar:
    st.header("Search settings")
    top_k = st.slider("Results to show", min_value=1, max_value=10, value=TOP_K)
    
    sparse_mode = st.radio(
        "Sparse retriever",
        options=["tfidf", "bm25"],
        index=0,
        help="TF-IDF: better on small corpora. BM25: production-standard for large corpora.",
        horizontal=True,
    )
    
    use_rerank = st.toggle(
        "Cross-encoder re-ranking",
        value=False,
        help="Slower (~1.5s/query) but more precise on large corpora. "
            "Disabled by default — benchmarked as no gain on this small set.",
    )
    
    use_llm = st.toggle(
        "Generate LLM summaries (slow)",
        value=False,
        help="Uses Groq to summarize the paper. Requires GROQ_API_KEY in Streamlit Secrets or .env.",
    )
    
    st.divider()
    show_abstract = st.toggle("Show full abstract", value=True)
    show_scores = st.toggle("Show score breakdown", value=True)

    st.divider()
    st.caption(f"Loaded index — {top_k} results per query")


# ---------- Load retriever (cached so models load once) ----------
@st.cache_resource
def get_retriever(use_reranker: bool, sparse: str):
    return HybridRetriever(use_reranker=use_reranker, sparse=sparse)


# This line now runs AFTER the index has been built (if it was missing)
retriever = get_retriever(use_rerank, sparse_mode)

# ---------- Search input ----------
query = st.text_input(
    "Search papers",
    placeholder="e.g. retrieval augmented generation for language models",
    key="query_input",
)

if query:
    with st.spinner("Searching…"):
        hits = retriever.search(query, top_k=top_k)

    if not hits:
        st.warning("No results. Try a broader query.")
    else:
        mode = "cross-encoder" if use_rerank else "bi-encoder"
        st.markdown(f"**{len(hits)} results** — retrieval mode: `{mode}` / `{sparse_mode}`")

        for rank, hit in enumerate(hits, 1):
            paper = hit["paper"]

            with st.container(border=True):
                # Header row: rank + title + score badge
                col_title, col_score = st.columns([5, 1])
                with col_title:
                    st.markdown(f"### {rank}. {paper.title}")
                    st.caption(f"`{paper.filename}`")
                with col_score:
                    st.metric("Score", f"{hit['score']:.3f}")

                # Score breakdown
                if show_scores:
                    if hit.get("rerank") is not None:
                        st.caption(
                            f"sparse = {hit['sparse']:.2f}  ·  "
                            f"dense = {hit['dense']:.2f}  ·  "
                            f"rerank = {hit['rerank']:.3f}"
                        )
                    else:
                        st.caption(
                            f"sparse = {hit['sparse']:.2f}  ·  "
                            f"dense = {hit['dense']:.2f}  ·  "
                            f"rerank = n/a"
                        )

                # Abstract in expander
                if show_abstract:
                    with st.expander("Abstract"):
                        st.write(paper.abstract or "_not extracted_")

                # Method section if available
                if paper.methodology:
                    with st.expander("Methodology (extracted)"):
                        st.write(paper.methodology[:2000])

                # LLM Summary (only if toggle is on)
                if use_llm:
                    with st.spinner("Generating summary…"):
                        summary = summarize(paper)
                    if summary:
                        verified = summary.get("verified", False)
                        confidence = summary.get("confidence_score", 0.0)
                        
                        if verified:
                            st.success(f"✅ LLM Summary (Verified | Confidence: {confidence:.2f})")
                        else:
                            st.warning(f"⚠️ LLM Summary (Unverified — Potential Hallucination | Confidence: {confidence:.2f})")
                            
                        st.markdown(f"- **Problem:** {summary.get('problem', '-')}")
                        st.markdown(f"- **Method:** {summary.get('method', '-')}")
                        st.markdown(f"- **Result:** {summary.get('key_result', '-')}")
                        st.markdown(f"- **Limits:** {summary.get('limitations', '-')}")
                    else:
                        st.info("Summary unavailable — check your GROQ_API_KEY in Streamlit Secrets or local .env.")

else:
    st.info(
        "👈 Enter a query above to search your paper corpus. "
        "Examples:\n"
        "- `retrieval augmented generation for language models`\n"
        "- `transformer attention mechanism`\n"
        "- `long context language models`"
    )

# ---------- Footer ----------
st.divider()
st.caption(
    "Built with PyMuPDF · sentence-transformers (BGE-small) · scikit-learn · Streamlit"
)