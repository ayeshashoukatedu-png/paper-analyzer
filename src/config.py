from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "data" / "papers"
ARTIFACTS_DIR = ROOT / "artifacts"
CACHE_DIR = ARTIFACTS_DIR / "cache"

def _ensure_dir(path: Path) -> None:
    """Create directory if missing. Works around Python 3.14 + OneDrive mkdir bug."""
    if not path.is_dir():
        try:
            path.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            pass  # already exists as reparse point — that's fine

for d in (PAPERS_DIR, ARTIFACTS_DIR, CACHE_DIR):
    _ensure_dir(d)

# Retrieval
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOP_K = 5
TFIDF_WEIGHT = 0.3
DENSE_WEIGHT = 0.7

# LLM
GROQ_MODEL = "openai/gpt-oss-20b"
# Section heading aliases (lowercase, matched against line start)
SECTION_HEADINGS = {
    "abstract":    ["abstract", "a b s t r a c t"],
    "methodology": ["method", "methods", "methodology", "approach",
                    "proposed method", "proposed approach", "our method"],
    "conclusion":  ["conclusion", "conclusions", "concluding remarks", "summary"],
}

# Lines that mark the END of an abstract (used for abstract extraction only).
# Kept separate from SECTION_HEADINGS so methodology/conclusion behaviour is unchanged.
ABSTRACT_END_EXACT = ["introduction", "related work"]
ABSTRACT_END_PREFIX = ["keywords", "key words", "index terms", "ccs concepts"]

# Lines that end a methodology / conclusion section (issue C5).
SECTION_END_ALWAYS = ["references", "bibliography", "acknowledgments",
                      "acknowledgements", "appendix", "appendices"]
METHOD_END_EXTRA = ["related work", "experiments", "experimental results", "results",
                    "results and discussion", "evaluation", "discussion"]

# Optional BGE query instruction. Empty = unchanged behaviour; compare via eval/evaluate.py.
QUERY_PREFIX = ""