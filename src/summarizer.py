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

try:
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = set()


def _cache_path(p: Paper) -> Path:
    h = hashlib.md5((p.title + p.abstract + p.methodology).encode()).hexdigest()
    return CACHE_DIR / f"{h}.json"


def _get_keywords(text: str) -> set[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    words = word_tokenize(text)
    return {w for w in words if w not in STOP_WORDS and len(w) > 3}


def _verify_summary(summary: dict, source_text: str) -> tuple[bool, float]:
    source_keywords = _get_keywords(source_text)
    if not source_keywords:
        return False, 0.0

    summary_text = " ".join(str(v) for v in summary.values())
    summary_keywords = _get_keywords(summary_text)
    
    if not summary_keywords:
        return False, 0.0

    overlap = source_keywords.intersection(summary_keywords)
    confidence = len(overlap) / len(summary_keywords) if summary_keywords else 0.0
    is_verified = confidence >= 0.30
    return is_verified, round(confidence, 2)


def summarize(paper: Paper, api_key: str = None) -> dict | None:
    # Get API key: prioritize explicit arg, fallback to env
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        log.warning("GROQ_API_KEY not set — summarization will be skipped.")
        return None

    try:
        from groq import Groq
        client = Groq(api_key=key)
    except Exception as e:
        log.warning(f"Groq client init failed: {e}")
        return None

    cache = _cache_path(paper)
    if cache.exists():
        return json.loads(cache.read_text())

    user_msg = (
        f"TITLE: {paper.title}\n\n"
        f"ABSTRACT: {paper.abstract}\n\n"
        f"METHOD: {paper.methodology or '(not extracted)'}"
    )

    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            
            content = resp.choices[0].message.content
            if content is None:
                raise ValueError("Empty LLM response")
            
            data = json.loads(content)
            
            source_text = f"{paper.abstract} {paper.methodology}"
            is_verified, confidence = _verify_summary(data, source_text)
            
            data["verified"] = is_verified
            data["confidence_score"] = confidence
            
            cache.write_text(json.dumps(data, indent=2))
            return data
            
        except Exception as e:
            log.warning(f"LLM attempt {attempt + 1} failed: {e}")

    return None