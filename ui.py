"""
Streamlit UI for the Academic Paper Analyzer.
"""
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

# Load secrets safely
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from src.config import ARTIFACTS_DIR, PAPERS_DIR, TOP_K
from src.index_check import ARTIFACT_FILES, IndexProblem, index_stamp, verify_files
from src.retriever import HybridRetriever
import src.summarizer as summ
from src.summarizer import LLMError

# ---------- Page config ----------
st.set_page_config(page_title="Paper Analyzer", page_icon="📚", layout="wide")

# ---------- Load Custom CSS ----------
def load_css(file_path):
    with open(file_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

css_path = Path(__file__).parent / "styles" / "custom.css"
if css_path.exists():
    load_css(css_path)
else:
    st.warning("CSS file not found. UI will use default Streamlit styling.")

# ---------- Hero Section ----------
st.title("📚 Academic Paper Analyzer")
st.markdown("""
    <div style='font-size: 1.1em; color: #8B949E; margin-bottom: 20px;'>
    Hybrid semantic search with AI synthesis, comparison, and hallucination detection. 
    <b>AI text is generated from extracted abstracts and can be wrong - check the source paper.</b>
    </div>
""", unsafe_allow_html=True)

# ---------- Index availability ----------
def _build_index_with_ui() -> None:
    try:
        if not list(PAPERS_DIR.glob("*.pdf")):
            with st.spinner("First-time setup: downloading papers (this can take several minutes)..."):
                subprocess.run([sys.executable, "bulk_download.py"], check=True, timeout=1800)
        with st.spinner("Building the search index (this can take several minutes)..."):
            from src.indexer import build_index
            build_index()
    except Exception as e:
        st.error(f"Index build failed: {e}")
        st.stop()

@st.cache_data(show_spinner=False)
def _index_problems(stamp: tuple) -> list[str]:
    return verify_files(ARTIFACTS_DIR)

if [f for f in ARTIFACT_FILES if not (ARTIFACTS_DIR / f).exists()]:
    _build_index_with_ui()
else:
    _problems = _index_problems(index_stamp(ARTIFACTS_DIR))
    if _problems:
        st.error("The search index looks damaged: " + "; ".join(_problems))
        if st.button("Rebuild index"):
            _build_index_with_ui()
            st.rerun()
        st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Search settings")
    top_k = st.slider("Results to show", min_value=1, max_value=10, value=TOP_K)
    sparse_mode = st.radio("Sparse retriever", ["tfidf", "bm25"], horizontal=True)
    use_rerank = st.toggle("Cross-encoder re-ranking", value=False)

    st.divider()
    show_abstract = st.toggle("Show full abstract", value=True)
    show_scores = st.toggle("Show score breakdown", value=True)

@st.cache_resource(show_spinner="Loading search models...")
def get_retriever(use_reranker: bool, sparse: str):
    return HybridRetriever(use_reranker=use_reranker, sparse=sparse)

try:
    retriever = get_retriever(use_rerank, sparse_mode)
except (IndexProblem, FileNotFoundError) as e:
    st.error(f"Could not load the search index: {e}")
    st.stop()

papers_by_id = {p.paper_id: p for p in retriever.papers}
st.sidebar.caption(f"Searching {len(retriever.papers)} papers · {top_k} results per query")

# ---------- Session state ----------
st.session_state.setdefault("selected_ids", [])
st.session_state.setdefault("llm_results", {})

def _on_select(pid: str) -> None:
    key = f"chk_{pid}"
    sel = st.session_state.selected_ids
    if st.session_state.get(key):
        if pid not in sel:
            if len(sel) < 2:
                sel.append(pid)
            else:
                st.session_state[key] = False
                st.session_state["select_notice"] = "You can compare at most 2 papers. Untick one first."
    elif pid in sel:
        sel.remove(pid)

def _clear_selection() -> None:
    for pid in st.session_state.selected_ids:
        st.session_state[f"chk_{pid}"] = False
    st.session_state.selected_ids = []

def _run_llm(key, fn, *args):
    try:
        st.session_state.llm_results[key] = ("ok", fn(*args, api_key=os.environ.get("GROQ_API_KEY")))
    except LLMError as e:
        st.session_state.llm_results[key] = ("error", e.user_message)

def _show_llm_result(key) -> None:
    status, value = st.session_state.llm_results[key]
    if status == "ok":
        st.markdown(value)
    else:
        st.error(value)

def _render_summary(s: dict) -> None:
    verdict = s.get("verdict", "unsupported")
    score = s.get("confidence_score", 0.0)
    
    if verdict == "supported":
        badge_class = "badge-supported"
        label = "✅ Summary matches source text"
    elif verdict == "partially_supported":
        badge_class = "badge-warning"
        label = "⚠️ Summary contains inferred or paraphrased claims"
    else:
        badge_class = "badge-danger"
        label = "❌ Summary contains external or hallucinated claims"

    st.markdown(f"""
        <div class="evidence-badge {badge_class}">
            {label} · lexical support {score:.2f}
        </div>
    """, unsafe_allow_html=True)

    st.caption("Heuristic check of keywords, numbers and names against the extracted text. "
            "It cannot catch every error (for example reversed meanings).")
    
    if s.get("abstract_is_fallback"):
        st.warning("No abstract section was detected; this summary is based on the start of the document.")
    
    # Display the 4 fields with their individual status icons
    for c in s["claims"]:
        icon = "🟢" if c["claim_type"] == "explicit" else ("🟡" if c["claim_type"] == "inferred" else "🔴")
        st.markdown(f"{icon} **{c['field'].title()}:** {s[c['field']]}")
    
    with st.expander("Evidence check details"):
        for c in s["claims"]:
            icon = "🟢" if c["claim_type"] == "explicit" else ("🟡" if c["claim_type"] == "inferred" else "🔴")
            st.markdown(f"{icon} **{c['field'].title()}** - {c['claim_type'].title()}")
            for issue in c["issues"]:
                st.caption(f"• {issue}")
            if c["evidence"]:
                st.caption(f"Closest source sentence: “{c['evidence']}”")

def _get_keywords(text, n=5):
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    stopwords = {"this", "that", "with", "from", "their", "which", "these", "those", "such", "have", "been", "were", "they", "will", "would", "could", "should", "about", "using", "based", "paper", "results", "method", "propose"}
    valid = [w for w in words if w not in stopwords]
    return [word for word, count in Counter(valid).most_common(n)]

# ---------- Search ----------
query = st.text_input("Search papers", placeholder="e.g. retrieval augmented generation")

if not query:
    st.info("Type a topic or question above. Tick the box on two results to compare them.")
else:
    hits = retriever.search(query, top_k=top_k)

    if not hits:
        st.warning("No results. Try different or fewer keywords.")
    else:
        if len(hits) >= 2:
            top_papers = [h["paper"] for h in hits[:3]]
            skey = ("synth", query, tuple(p.paper_id for p in top_papers))
            if st.button("🧠 Synthesize top results (AI analysis)"):
                with st.spinner("Analyzing themes, differences, and gaps..."):
                    _run_llm(skey, summ.synthesize_papers, top_papers, query)
            if skey in st.session_state.llm_results:
                st.info("### 🤖 AI synthesis of the top papers (from abstracts)")
                _show_llm_result(skey)
                st.divider()

        if "select_notice" in st.session_state:
            st.warning(st.session_state.pop("select_notice"))

        for rank, hit in enumerate(hits, 1):
            paper = hit["paper"]
            pid = paper.paper_id
            
            with st.container(border=True):
                col1, col2 = st.columns([8, 1])
                
                with col1:
                    st.markdown(f"### {rank}. {paper.title}")
                    st.caption(f"`{paper.filename}`")
                
                with col2:
                    ckey = f"chk_{pid}"
                    if ckey not in st.session_state:
                        st.session_state[ckey] = pid in st.session_state.selected_ids
                    st.checkbox("Select", key=ckey, on_change=_on_select, args=(pid,))

                if show_scores:
                    r_val = f"{hit['rerank']:.3f}" if hit.get("rerank") is not None else "N/A"
                    st.markdown(f"""
                        <div class="metric-row">
                            <div class="metric-tile">
                                <div class="label">Sparse (BM25)</div>
                                <div class="value">{hit['sparse']:.2f}</div>
                            </div>
                            <div class="metric-tile">
                                <div class="label">Dense Vector</div>
                                <div class="value">{hit['dense']:.2f}</div>
                            </div>
                            <div class="metric-tile fused">
                                <div class="label">Fused Score</div>
                                <div class="value">{hit['score']:.2f}</div>
                            </div>
                            <div class="metric-tile">
                                <div class="label">Cross-Rerank</div>
                                <div class="value">{r_val}</div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                if show_abstract:
                    with st.expander("Abstract & Keywords"):
                        if getattr(paper, "abstract_is_fallback", False):
                            st.caption("⚠️ No abstract section detected - showing the start of the document.")
                        st.write(paper.abstract or "_not extracted_")
                        
                        if paper.abstract:
                            keywords = _get_keywords(paper.abstract)
                            pills_html = "".join(f'<span class="keyword-pill">{k}</span>' for k in keywords)
                            st.markdown(f'<div class="keyword-container">{pills_html}</div>', unsafe_allow_html=True)

                if paper.methodology:
                    with st.expander("Methodology (extracted)"):
                        st.write(paper.methodology[:2000])

                if st.toggle("Generate LLM summary for this paper", key=f"sum_{pid}"):
                    skey = ("sum", pid)
                    if skey not in st.session_state.llm_results:
                        with st.spinner("Generating summary…"):
                            try:
                                st.session_state.llm_results[skey] = (
                                    "ok", summ.summarize(paper, api_key=os.environ.get("GROQ_API_KEY")))
                            except LLMError as e:
                                st.session_state.llm_results[skey] = ("error", e.user_message)
                    status, value = st.session_state.llm_results[skey]
                    if status == "ok":
                        _render_summary(value)
                    else:
                        st.error(value)
                        if st.button("Retry", key=f"retry_{pid}"):
                            del st.session_state.llm_results[skey]
                            st.rerun()

# ---------- Comparison ----------
selected = [i for i in st.session_state.selected_ids if i in papers_by_id]
if selected:
    st.divider()
    st.subheader("⚖️ Compare selected papers")
    for i in selected:
        st.write(f"• **{papers_by_id[i].title}**")
    st.button("Clear selection", on_click=_clear_selection)

    if len(selected) == 1:
        st.caption("Select one more paper (tick the box on a result card).")
    elif len(selected) == 2:
        p_a, p_b = (papers_by_id[i] for i in selected)
        ckey = ("cmp", p_a.paper_id, p_b.paper_id)
        if st.button("Run AI comparison"):
            with st.spinner("Comparing methods and results..."):
                _run_llm(ckey, summ.compare_papers, p_a, p_b)
        if ckey in st.session_state.llm_results:
            _show_llm_result(ckey)