"""
Streamlit UI for the Academic Paper Analyzer.
"""
import os
import subprocess
import sys

import streamlit as st

# Load secrets safely (running locally without secrets.toml is fine)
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
st.title("📚 Academic Paper Analyzer")
st.caption("Hybrid semantic search with AI synthesis and comparison. "
           "AI text is generated from extracted abstracts and can be wrong - check the source paper.")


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
    _build_index_with_ui()      # also repairs an index that was only partly written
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
    st.header("Search settings")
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
st.session_state.setdefault("llm_results", {})       # survives reruns (buttons are one-shot)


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
    """Run an LLM call once per key; keep the text or the precise error across reruns."""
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


_VERDICT_UI = {
    "supported": (st.success, "✅ Claims were found in the source text"),
    "partially_supported": (st.warning, "⚠️ Partially supported - check the flagged items"),
    "unsupported": (st.error, "❌ Unsupported claims detected - do not rely on this summary"),
}
_ICON = {"supported": "✅", "partially_supported": "⚠️", "unsupported": "❌"}


def _render_summary(s: dict) -> None:
    show, label = _VERDICT_UI.get(s["verdict"], (st.warning, "Unchecked"))
    show(f"{label} · lexical support {s['confidence_score']:.2f}")
    st.caption("Heuristic check of keywords, numbers and names against the extracted text. "
               "It cannot catch every error (for example reversed meanings).")
    if s.get("abstract_is_fallback"):
        st.warning("No abstract section was detected; this summary is based on the start of the document.")
    st.markdown(f"- **Problem:** {s['problem']}")
    st.markdown(f"- **Method:** {s['method']}")
    st.markdown(f"- **Result:** {s['key_result']}")
    st.markdown(f"- **Limits:** {s['limitations']}")
    with st.expander("Evidence check details"):
        for c in s["claims"]:
            st.markdown(f"{_ICON[c['status']]} **{c['field']}** - {c['status'].replace('_', ' ')}")
            for issue in c["issues"]:
                st.caption(f"• {issue}")
            if c["evidence"]:
                st.caption(f"Closest source sentence: “{c['evidence']}”")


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
                col1, col2, col3 = st.columns([0.5, 4.5, 1])

                with col1:
                    ckey = f"chk_{pid}"
                    if ckey not in st.session_state:   # widget state is dropped when not rendered
                        st.session_state[ckey] = pid in st.session_state.selected_ids
                    st.checkbox("Select", key=ckey, on_change=_on_select, args=(pid,))

                with col2:
                    st.markdown(f"### {rank}. {paper.title}")
                    st.caption(f"`{paper.filename}`")

                with col3:
                    st.metric("Score", f"{hit['score']:.3f}")

                if show_scores:
                    r_str = (f"rerank = {hit['rerank']:.3f}" if hit.get("rerank") is not None
                             else "rerank = n/a")
                    st.caption(f"sparse = {hit['sparse']:.2f} · dense = {hit['dense']:.2f} · {r_str}")

                if show_abstract:
                    with st.expander("Abstract"):
                        if getattr(paper, "abstract_is_fallback", False):
                            st.caption("⚠️ No abstract section detected - showing the start of the document.")
                        st.write(paper.abstract or "_not extracted_")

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

# ---------- Comparison (works across searches) ----------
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
