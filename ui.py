"""
Streamlit UI for the Academic Paper Analyzer.
"""
import os
import streamlit as st
from pathlib import Path

# Load Secrets safely
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass # If running locally without secrets.toml, fail silently

from src.config import TOP_K, ARTIFACTS_DIR
from src.retriever import HybridRetriever
import src.summarizer as summ

# ---------- Page config ----------
st.set_page_config(page_title="Paper Analyzer", page_icon="📚", layout="wide")
st.title("📚 Academic Paper Analyzer")
st.caption("Hybrid semantic search with AI Synthesis and Comparison.")

# ---------- Auto-build index & Download Data ----------
from src.config import PAPERS_DIR
import subprocess

if not (ARTIFACTS_DIR / "papers.pkl").exists():
    # If there are no PDFs, download them first (Streamlit Cloud)
    if not list(PAPERS_DIR.glob("*.pdf")):
        with st.spinner("First-time setup: Downloading 500 research papers... (This takes ~2 minutes)"):
            # Run the bulk download script
            subprocess.run(["python", "bulk_download.py"], check=True)
            
    with st.spinner("Building search index (Embedding 500 papers, takes ~3 minutes)..."):
        from src.indexer import build_index
        build_index()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Search settings")
    top_k = st.slider("Results to show", min_value=1, max_value=10, value=TOP_K)
    sparse_mode = st.radio("Sparse retriever", ["tfidf", "bm25"], horizontal=True)
    use_rerank = st.toggle("Cross-encoder re-ranking", value=False)
    
    st.divider()
    show_abstract = st.toggle("Show full abstract", value=True)
    show_scores = st.toggle("Show score breakdown", value=True)
    st.caption(f"Loaded index — {top_k} results per query")

@st.cache_resource
def get_retriever(use_reranker: bool, sparse: str):
    return HybridRetriever(use_reranker=use_reranker, sparse=sparse)

retriever = get_retriever(use_rerank, sparse_mode)

# ---------- Session State for Checkboxes ----------
if "selected_papers" not in st.session_state:
    st.session_state.selected_papers = []

def toggle_selection(paper):
    if paper in st.session_state.selected_papers:
        st.session_state.selected_papers.remove(paper)
    else:
        if len(st.session_state.selected_papers) < 2:
            st.session_state.selected_papers.append(paper)

# Safely get the API key (returns None if not found, avoids Streamlit errors)
api_key = os.environ.get("GROQ_API_KEY")

# ---------- Search ----------
query = st.text_input("Search papers", placeholder="e.g. retrieval augmented generation")

if query:
    hits = retriever.search(query, top_k=top_k)

    if not hits:
        st.warning("No results.")
    else:
        # --- SYNTHESIS MODE ---
        if len(hits) >= 2:
            if st.button("🧠 Synthesize Top Results (AI Analysis)"):
                with st.spinner("Analyzing themes, differences, and gaps..."):
                    top_papers = [h["paper"] for h in hits[:3]]
                    synthesis = summ.synthesize_papers(top_papers, query, api_key=api_key)
                
                if synthesis is not None:
                    st.info("### 🤖 AI Synthesis of Top Papers")
                    st.markdown(str(synthesis))
                    st.divider()
                else:
                    st.error("Synthesis failed. Check API key or try again.")

        # --- RESULTS LOOP ---
        for rank, hit in enumerate(hits, 1):
            paper = hit["paper"]
            with st.container(border=True):
                col1, col2, col3 = st.columns([0.5, 4.5, 1])
                
                # Checkbox for comparison
                with col1:
                    is_selected = paper in st.session_state.selected_papers
                    st.checkbox("Select", value=is_selected, key=f"chk_{rank}", on_change=toggle_selection, args=(paper,))
                
                # Title & File
                with col2:
                    st.markdown(f"### {rank}. {paper.title}")
                    st.caption(f"`{paper.filename}`")
                
                # Score
                with col3:
                    st.metric("Score", f"{hit['score']:.3f}")

                # Score breakdown
                if show_scores:
                    r_str = f"rerank = {hit['rerank']:.3f}" if hit.get('rerank') else "rerank = n/a"
                    st.caption(f"sparse = {hit['sparse']:.2f} · dense = {hit['dense']:.2f} · {r_str}")

                # Abstract
                if show_abstract:
                    with st.expander("Abstract"):
                        st.write(paper.abstract or "_not extracted_")

                # Methodology
                if paper.methodology:
                    with st.expander("Methodology (extracted)"):
                        st.write(paper.methodology[:2000])

                # Single LLM Summary
                if st.toggle("Generate LLM summary for this paper", key=f"sum_{rank}"):
                    with st.spinner("Generating summary…"):
                        summary = summ.summarize(paper, api_key=api_key)
                    
                    if summary is not None:
                        verified = summary.get("verified", False)
                        confidence = summary.get("confidence_score", 0.0)
                        if verified:
                            st.success(f"✅ Verified | Confidence: {confidence:.2f}")
                        else:
                            st.warning(f"⚠️ Unverified | Confidence: {confidence:.2f}")
                        st.markdown(f"- **Problem:** {summary.get('problem', '-')}")
                        st.markdown(f"- **Method:** {summary.get('method', '-')}")
                        st.markdown(f"- **Result:** {summary.get('key_result', '-')}")
                        st.markdown(f"- **Limits:** {summary.get('limitations', '-')}")
                    else:
                        st.error("LLM summary unavailable. Check GROQ_API_KEY.")

        # --- COMPARISON MODE ---
        if len(st.session_state.selected_papers) == 2:
            st.divider()
            st.subheader("⚖️ Compare Selected Papers")
            p_a, p_b = st.session_state.selected_papers
            st.write(f"You selected: **{p_a.title[:50]}...** vs **{p_b.title[:50]}...**")
            
            if st.button("Run AI Comparison"):
                with st.spinner("Comparing methods and results..."):
                    comparison = summ.compare_papers(p_a, p_b, api_key=api_key)
                
                if comparison is not None:
                    st.markdown(str(comparison))
                else:
                    st.error("Comparison failed. Check API key.")