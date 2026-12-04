import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from src.config import CACHE_DIR, GROQ_MODEL
from src.extractor import Paper
from src.utils import log

load_dotenv()

_client = None
_api_key = os.getenv("GROQ_API_KEY")
if _api_key:
    try:
        from groq import Groq
        _client = Groq(api_key=_api_key)
    except Exception as e:
        log.warning(f"Groq client init failed: {e}")
else:
    log.warning("GROQ_API_KEY not set — summarization will be skipped.")


SYSTEM_PROMPT = (
    "You are a research assistant. Given a paper's title, abstract and method, "
    "return ONLY a JSON object with exactly these keys: "
    '{"problem": "...", "method": "...", "key_result": "...", "limitations": "..."}. '
    "Each value must be under 40 words, plain English, no markdown."
)


def _cache_path(p: Paper) -> Path:
    h = hashlib.md5((p.title + p.abstract + p.methodology).encode()).hexdigest()
    return CACHE_DIR / f"{h}.json"


def summarize(paper: Paper) -> dict | None:
    if _client is None:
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
            resp = _client.chat.completions.create(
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
            cache.write_text(json.dumps(data, indent=2))
            return data
        except Exception as e:
            log.warning(f"LLM attempt {attempt + 1} failed: {e}")

    return None