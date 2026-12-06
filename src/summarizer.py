import hashlib
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from src.config import CACHE_DIR, GROQ_MODEL
from src.extractor import Paper
from src.utils import log

# Download NLTK data quietly on first run
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

load_dotenv()

SYSTEM_PROMPT = (
    "You are a research assistant. Given a paper's title, abstract and method, "
    "return ONLY a JSON object with exactly these keys: "
    '{"problem": "...", "method": "...", "key_result": "...", "limitations": "..."}. '
    "Each value must be under 40 words, plain English, no markdown."
)

SYNTHESIS_PROMPT = (
    "You are an expert research synthesizer. You are given the abstracts of the top 3 papers "
    "retrieved for a user's query. Read them and write a concise synthesis. "
    "Format your output in Markdown with three sections: "
    "1. **Core Themes** (What do they all have in common?) "
    "2. **Key Differences** (How do their approaches or goals differ?) "
    "3. **Gaps & Future Work** (What is missing or what should be researched next?) "
    "Do not use JSON. Just write the Markdown."
)

COMPARE_PROMPT = (
    "You are an expert at comparing research methods. You are given two paper abstracts. "
    "Output a Markdown table with exactly these columns: "
    "| Feature | Paper A | Paper B | "
    "Compare them on: Problem, Method, Key Result, and Limitations. "
    "Then, add a short paragraph at the bottom stating which paper seems more practical for real-world use and why."
)

try:
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = set()


def _get_client(api_key: str = None):
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq
        return Groq(api_key=key)
    except Exception as e:
        log.warning(f"Groq client init failed: {e}")
        return None


def _cache_path(prefix: str, text: str) -> Path:
    h = hashlib.md5(text.encode()).hexdigest()
    return CACHE_DIR / f"{prefix}_{h}.json"


def _get_keywords(text: str) -> set[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    words = word_tokenize(text)
    return {w for w in words if w not in STOP_WORDS and len(w) > 3}


def _verify_summary(summary: dict, source_text: str) -> tuple[bool, float]:
    source_keywords = _get_keywords(source_text)
    if not source_keywords: return False, 0.0
    summary_text = " ".join(str(v) for v in summary.values())
    summary_keywords = _get_keywords(summary_text)
    if not summary_keywords: return False, 0.0
    overlap = source_keywords.intersection(summary_keywords)
    confidence = len(overlap) / len(summary_keywords) if summary_keywords else 0.0
    return (confidence >= 0.30), round(confidence, 2)


def summarize(paper: Paper, api_key: str = None) -> dict | None:
    client = _get_client(api_key)
    if not client: return None

    cache = _cache_path("sum", paper.title + paper.abstract + paper.methodology)
    if cache.exists():
        return json.loads(cache.read_text())

    user_msg = f"TITLE: {paper.title}\n\nABSTRACT: {paper.abstract}\n\nMETHOD: {paper.methodology or '(not extracted)'}"
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
            is_verified, confidence = _verify_summary(data, f"{paper.abstract} {paper.methodology}")
            data["verified"] = is_verified
            data["confidence_score"] = confidence
            cache.write_text(json.dumps(data, indent=2))
            return data
        except Exception as e:
            log.warning(f"Summarize failed: {e}")
    return None


def synthesize_papers(papers: list[Paper], query: str, api_key: str = None) -> str | None:
    """Takes top 3 papers and generates a markdown synthesis."""
    client = _get_client(api_key)
    if not client: return None

    combined_text = "\n\n---\n\n".join(
        f"Title: {p.title}\nAbstract: {p.abstract}" for p in papers
    )
    cache = _cache_path("synth", query + combined_text)
    if cache.exists():
        return cache.read_text()

    user_msg = f"User Query: {query}\n\nPapers:\n{combined_text}"
    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "system", "content": SYNTHESIS_PROMPT}, {"role": "user", "content": user_msg}],
            temperature=0.3,
        )
        text = resp.choices[0].message.content
        cache.write_text(text)
        return text
    except Exception as e:
        log.warning(f"Synthesis failed: {e}")
        return None


def compare_papers(paper_a: Paper, paper_b: Paper, api_key: str = None) -> str | None:
    """Compares two papers and outputs a markdown table."""
    client = _get_client(api_key)
    if not client: return None

    combined_text = f"Paper A:\nTitle: {paper_a.title}\nAbstract: {paper_a.abstract}\n\nPaper B:\nTitle: {paper_b.title}\nAbstract: {paper_b.abstract}"
    cache = _cache_path("comp", combined_text)
    if cache.exists():
        return cache.read_text()

    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "system", "content": COMPARE_PROMPT}, {"role": "user", "content": combined_text}],
            temperature=0.2,
        )
        text = resp.choices[0].message.content
        cache.write_text(text)
        return text
    except Exception as e:
        log.warning(f"Comparison failed: {e}")
        return None